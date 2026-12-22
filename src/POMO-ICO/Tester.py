import pandas as pd
from utils import *
from torch.optim import Adam as Optimizer
from models.SINGLEModel_cond_init import SINGLEModel

import numpy as np
import pdb
import copy
import matplotlib.pyplot as plt


class Tester:
    def __init__(self, args, env_params, model_params, tester_params):

        # save arguments
        self.args = args
        self.env_params = env_params
        self.model_params = model_params
        self.tester_params = tester_params
        self.lam_init = tester_params['lam_init']
        self.lr = tester_params['lr']
        self.lam_warmup_rollouts = tester_params['lam_warmup_rollouts']
        self.lam_max = tester_params['lam_max']
        self.lam_reset_on_feasible = tester_params['lam_reset_on_feasible']
        schedule = tester_params['lam_schedule']
        self.lam_schedule = None if schedule is None else [float(x) for x in schedule.split(',')]
        self.pid_form = tester_params.get('pid_form', 'positional')
        self.pid_scale = tester_params.get('pid_scale', 1.0)
        temperature_schedule = tester_params.get('temperature_schedule')
        self.temperature_schedule = None if temperature_schedule is None else [float(x) for x in temperature_schedule.split(',')]
        temperature_aug_schedule = tester_params.get('temperature_aug_schedule')
        self.temperature_aug_schedule = None if temperature_aug_schedule is None else [float(x) for x in temperature_aug_schedule.split(',')]
        self.pid_start_iteration = tester_params.get('pid_start_iteration', 0)
        self.pid_aug_count = tester_params.get('pid_aug_count', 8)
        self.pid_aug_offset = tester_params.get('pid_aug_offset', 0)
        self.pid_only_unresolved = tester_params.get('pid_only_unresolved', False)
        self.pid_state_adaptive = tester_params.get('pid_state_adaptive', False)
        self.resolved_pid_scale = tester_params.get('resolved_pid_scale', 1.0)
        self.unresolved_temperature = tester_params.get('unresolved_temperature', 1.0)
        self.resolved_temperature = tester_params.get('resolved_temperature', 1.0)
        self.unresolved_temperature_late = tester_params.get('unresolved_temperature_late')
        self.temperature_switch_iteration = tester_params.get('temperature_switch_iteration', 0)
        self.unresolved_temperature_aug_scales = tester_params.get('unresolved_temperature_aug_scales')
        self.late_temperature_aug_scales_only = tester_params.get('late_temperature_aug_scales_only', False)
        self.pid_gain_aug_schedule = tester_params.get('pid_gain_aug_schedule')
        self.iterations = tester_params['iterations']
        if self.lam_schedule is not None and len(self.lam_schedule) != self.iterations:
            raise ValueError("lam_schedule must contain exactly one value per iteration")
        if self.temperature_schedule is not None:
            if len(self.temperature_schedule) != self.iterations:
                raise ValueError("temperature_schedule must contain exactly one value per iteration")
            if any(x <= 0 for x in self.temperature_schedule):
                raise ValueError("all sampling temperatures must be positive")
        if self.temperature_aug_schedule is not None:
            if len(self.temperature_aug_schedule) != tester_params['aug_factor']:
                raise ValueError("temperature_aug_schedule must contain exactly one value per augmented view")
            if any(x <= 0 for x in self.temperature_aug_schedule):
                raise ValueError("all augmented-view sampling temperatures must be positive")
        if self.temperature_schedule is not None and self.temperature_aug_schedule is not None:
            raise ValueError("use either temperature_schedule or temperature_aug_schedule, not both")
        if self.pid_state_adaptive:
            if self.temperature_schedule is not None or self.temperature_aug_schedule is not None:
                raise ValueError("state-adaptive PID supplies its own temperatures")
            if self.resolved_pid_scale < 0:
                raise ValueError("resolved_pid_scale must be non-negative")
            if self.unresolved_temperature <= 0 or self.resolved_temperature <= 0:
                raise ValueError("state-adaptive temperatures must be positive")
            if self.unresolved_temperature_late is not None and self.unresolved_temperature_late <= 0:
                raise ValueError("late unresolved temperature must be positive")
            if not 0 <= self.temperature_switch_iteration < self.iterations:
                raise ValueError("temperature_switch_iteration must be in [0, iterations)")
            if self.unresolved_temperature_aug_scales is not None:
                self.unresolved_temperature_aug_scales = [
                    float(value) for value in self.unresolved_temperature_aug_scales.split(',')
                ]
                if len(self.unresolved_temperature_aug_scales) != self.tester_params['aug_factor']:
                    raise ValueError("unresolved_temperature_aug_scales must contain aug_factor values")
                if any(value <= 0 for value in self.unresolved_temperature_aug_scales):
                    raise ValueError("unresolved_temperature_aug_scales values must be positive")
            if self.pid_gain_aug_schedule is not None:
                self.pid_gain_aug_schedule = [
                    float(value) for value in self.pid_gain_aug_schedule.split(',')
                ]
                if len(self.pid_gain_aug_schedule) != self.tester_params['aug_factor']:
                    raise ValueError("pid_gain_aug_schedule must contain aug_factor values")
                if any(value <= 0 for value in self.pid_gain_aug_schedule):
                    raise ValueError("pid_gain_aug_schedule values must be positive")
        if self.pid_form == 'feedforward' and self.lam_schedule is None:
            raise ValueError("feedforward PID requires lam_schedule")
        self.lagrange = tester_params['lagrange']
        self.K_P = tester_params['K_P']
        self.K_I = tester_params['K_I']
        self.K_D = tester_params['K_D']
        
        self.eas = tester_params['eas']

        # ENV, MODEL, & Load checkpoint
        self.envs = get_env(self.args.problem)  # Env Class
        self.device = args.device
        checkpoint = torch.load(args.checkpoint, map_location=self.device)
        self.model = SINGLEModel(**self.model_params)
        num_param(self.model)
        try:
            self.model.load_state_dict(checkpoint["model_state_dict"], strict=False)
            # self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        except:
            self.model.load_state_dict(checkpoint, strict=False)
            # self.model.load_state_dict(checkpoint, strict=True)
        print(">> Checkpoint ({}) Loaded!".format(args.checkpoint))

        self.secondary_model = None
        secondary_checkpoint = tester_params['secondary_checkpoint']
        self.secondary_start_iteration = tester_params['secondary_start_iteration']
        if secondary_checkpoint is not None:
            if self.secondary_start_iteration is None:
                raise ValueError("secondary_start_iteration is required with secondary_checkpoint")
            if not 0 < self.secondary_start_iteration < self.iterations:
                raise ValueError("secondary_start_iteration must be between 1 and iterations - 1")
            if self.eas:
                raise ValueError("secondary_checkpoint is not supported with EAS")
            secondary_state = torch.load(secondary_checkpoint, map_location=self.device)
            cpu_rng_state = torch.random.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state(self.device) if torch.cuda.is_available() else None
            self.secondary_model = SINGLEModel(**self.model_params)
            try:
                self.secondary_model.load_state_dict(secondary_state["model_state_dict"], strict=False)
            except (KeyError, TypeError):
                self.secondary_model.load_state_dict(secondary_state, strict=False)
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, self.device)
            print(">> Secondary checkpoint ({}) Loaded from iteration {}!".format(
                secondary_checkpoint, self.secondary_start_iteration))

        self.tertiary_model = None
        tertiary_checkpoint = tester_params['tertiary_checkpoint']
        self.tertiary_start_iteration = tester_params['tertiary_start_iteration']
        if tertiary_checkpoint is not None:
            if self.secondary_model is None:
                raise ValueError("tertiary_checkpoint requires secondary_checkpoint")
            if self.tertiary_start_iteration is None:
                raise ValueError("tertiary_start_iteration is required with tertiary_checkpoint")
            if not self.secondary_start_iteration < self.tertiary_start_iteration < self.iterations:
                raise ValueError("tertiary_start_iteration must follow secondary_start_iteration")
            tertiary_state = torch.load(tertiary_checkpoint, map_location=self.device)
            cpu_rng_state = torch.random.get_rng_state()
            cuda_rng_state = torch.cuda.get_rng_state(self.device) if torch.cuda.is_available() else None
            self.tertiary_model = SINGLEModel(**self.model_params)
            try:
                self.tertiary_model.load_state_dict(tertiary_state["model_state_dict"], strict=False)
            except (KeyError, TypeError):
                self.tertiary_model.load_state_dict(tertiary_state, strict=False)
            torch.random.set_rng_state(cpu_rng_state)
            if cuda_rng_state is not None:
                torch.cuda.set_rng_state(cuda_rng_state, self.device)
            print(">> Tertiary checkpoint ({}) Loaded from iteration {}!".format(
                tertiary_checkpoint, self.tertiary_start_iteration))

        if self.tester_params["lazy_pip_model"] and self.tester_params["use_predicted_PI_mask"]:
            self.lazy_model = SINGLEModel(**self.model_params)
        else:
            self.lazy_model = None

        if args.pip_checkpoint and self.tester_params["use_predicted_PI_mask"]:
            checkpoint_fullname = args.pip_checkpoint
            checkpoint = torch.load(checkpoint_fullname, map_location=self.device)
            try:
                self.lazy_model.load_state_dict(checkpoint['model_state_dict'], strict=True)
            except:
                self.lazy_model.load_state_dict(checkpoint, strict=True)
            try:
                print(">> Load lazy PIP-D model from {} [Accuracy: {:.4f}%; Infeasible: {:.4f}%; Feasible: {:.4f}%]".format(
                        checkpoint_fullname, checkpoint['accuracy'] * 100, checkpoint['infsb_accuracy'] * 100,
                                             checkpoint['fsb_accuracy'] * 100))
            except:
                print(">> Load lazy PIP-D model from {}".format(checkpoint_fullname))

        # load dataset
        if tester_params['test_set_path'] is None or tester_params['test_set_path'].endswith(".pkl"):
            self.data_dir = "../../data"
        else:
            # for solving instances with CVRPLIB format
            self.path_list = [os.path.join(tester_params['test_set_path'], f) for f in sorted(os.listdir(tester_params['test_set_path']))] \
                if os.path.isdir(tester_params['test_set_path']) else [tester_params['test_set_path']]
            # assert self.path_list[-1].endswith(".vrp"), "Unsupported file types."

        # utility
        self.time_estimator = TimeEstimator()

    def run(self):
        for env_class in self.envs:
            start_time = time.time()
            compute_gap = not (self.tester_params['test_set_path'] is not None and self.tester_params['test_set_opt_sol_path'] is None)
            scores, aug_scores, sol_infeasible_rate, ins_infeasible_rate = self._test(env_class, compute_gap=compute_gap)
            print(">> Evaluation finished within {:.2f}s\n".format(time.time() - start_time))
        return scores, aug_scores, sol_infeasible_rate, ins_infeasible_rate

    def _test(self, env_class, compute_gap=False):
        self.time_estimator.reset()
        env = env_class(**self.env_params)
        score_AM, gap_AM, sol_infeasible_rate_AM, ins_infeasible_rate_AM = AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()
        aug_score_AM, aug_gap_AM = AverageMeter(), AverageMeter()
        scores, aug_scores = torch.zeros(0).to(self.device), torch.zeros(0).to(self.device)
        opt_sols = torch.zeros(0).to(self.device)
        infeasible_instance_indices = []
        episode, test_num_episode = 0, self.tester_params['test_episodes']

        data_path = self.tester_params['test_set_path'] if self.tester_params['test_set_path'] \
            else os.path.join(self.data_dir, env.problem, "{}{}_uniform.pkl".format(env.problem.lower(), env.problem_size))
            
        while episode < test_num_episode:
            remaining = test_num_episode - episode
            batch_size = min(self.tester_params['test_batch_size'], remaining)
            data = env.load_dataset(data_path, offset=episode, num_samples=batch_size)
            score, aug_score, all_score, all_aug_score, sol_infeasible_rate, ins_infeasible_rate, no_aug_feasible, aug_feasible = self._test_one_batch(data, env)
            infeasible_instance_indices.extend(
                (episode + torch.nonzero(~aug_feasible, as_tuple=False).flatten()).cpu().tolist()
            )
            score_AM.update(score, batch_size)
            aug_score_AM.update(aug_score, batch_size)
            sol_infeasible_rate_AM.update(sol_infeasible_rate * 100, batch_size)
            ins_infeasible_rate_AM.update(ins_infeasible_rate * 100, batch_size)
            scores = torch.cat((scores, all_score), dim=0)
            aug_scores = torch.cat((aug_scores, all_aug_score), dim=0)

            if compute_gap:
                opt_sol_path = self.tester_params['test_set_opt_sol_path'] if self.tester_params['test_set_opt_sol_path'] \
                    else get_opt_sol_path(os.path.join(self.data_dir, env.problem), env.problem, env.problem_size)
                print(">> Load optimal solution path: {}".format(opt_sol_path))
                opt_sol = load_dataset(opt_sol_path, disable_print=True)[episode: episode + batch_size]  # [(obj, route), ...]
                opt_sol = [i[0] /100 for i in opt_sol] if self.args.problem=="TSPTW" else [i[0]  for i in opt_sol]
                opt_sols = torch.cat((opt_sols, torch.tensor(opt_sol).float()), dim=0)
                if self.tester_params['fsb_dist_only']:
                    gap, aug_gap = [], []
                    for i in range(batch_size):
                        if no_aug_feasible[i]:
                            gap.append((all_score[i].item() - opt_sol[i]) / opt_sol[i] * 100)
                        if aug_feasible[i]:
                            aug_gap.append((all_aug_score[i].item() - opt_sol[i]) / opt_sol[i] * 100 )
                    if len(gap):
                        gap_AM.update(sum(gap) / len(gap), len(gap))
                    if len(aug_gap):
                        aug_gap_AM.update(sum(aug_gap) / len(aug_gap), len(aug_gap))
                else:
                    gap = [(all_score[i].item() - opt_sol[i]) / opt_sol[i] * 100 for i in range(batch_size)]
                    aug_gap = [(all_aug_score[i].item() - opt_sol[i]) / opt_sol[i] * 100 for i in range(batch_size)]
                    gap_AM.update(sum(gap)/batch_size, batch_size)
                    aug_gap_AM.update(sum(aug_gap)/batch_size, batch_size)

            episode += batch_size

            elapsed_time_str, remain_time_str = self.time_estimator.get_est_string(episode, test_num_episode)
            print("episode {:3d}/{:3d}, Elapsed[{}], Remain[{}], score:{:.3f}, aug_score:{:.3f}, Sol-Infeasible_rate: {:.3f}, Ins-Infeasible_rate: {:.3f}".format(
                episode, test_num_episode, elapsed_time_str, remain_time_str, score, aug_score, sol_infeasible_rate, ins_infeasible_rate))

            all_done = (episode == test_num_episode)

            if all_done:
                print(" \n*** Test Done on {} *** ".format(env.problem))
                print(" NO-AUG SCORE: {}, Gap: {:.4f} ".format(score_AM.avg, gap_AM.avg))
                print(" AUGMENTATION SCORE: {}, Gap: {:.4f} ".format(aug_score_AM.avg, aug_gap_AM.avg))
                print("{:.3f} ({:.3f}%)".format(score_AM.avg, gap_AM.avg))
                print("{:.3f} ({:.3f}%)".format(aug_score_AM.avg, aug_gap_AM.avg))
                print("Solution level Infeasible rate: {:.3f}%".format(sol_infeasible_rate_AM.avg))
                print("Instance level Infeasible rate: {:.3f}%".format(ins_infeasible_rate_AM.avg))
                if self.tester_params.get('output_infeasible_indices_path') is not None:
                    with open(self.tester_params['output_infeasible_indices_path'], 'w') as output_file:
                        output_file.write('\n'.join(str(index) for index in infeasible_instance_indices))
                        if infeasible_instance_indices:
                            output_file.write('\n')
                    print("Infeasible instance indices saved to {}".format(
                        self.tester_params['output_infeasible_indices_path']))
                
        return scores, aug_scores, sol_infeasible_rate_AM.avg, ins_infeasible_rate_AM.avg

    def _test_one_batch(self, test_data, env):
        aug_factor = self.tester_params['aug_factor']
        batch_size = test_data.size(0) if isinstance(test_data, torch.Tensor) else test_data[-1].size(0)
        sample_size = self.tester_params['sample_size'] if self.model_params['eval_type'] == "softmax" else 1
        if self.eas and sample_size != 1:
            raise ValueError("EAS currently requires sample_size=1")

        # Ready
        self.model.eval()
        if self.secondary_model is not None:
            self.secondary_model.eval()
        if self.tertiary_model is not None:
            self.tertiary_model.eval()
        with torch.no_grad():
            env.load_problems(batch_size, problems=test_data, aug_factor=aug_factor, normalize=True)
            reset_state, _, _ = env.reset()
            lam = self.lam_init * torch.ones(batch_size * aug_factor, 1, 1)
            # self.model.pre_forward(reset_state, lam)
            if self.model_params["pip_decoder"] and self.lazy_model is not None:
                self.lazy_model.eval()
                self.lazy_model.pre_forward(reset_state)

        if self.eas:
            # add eas layer
            self.model.decoder.add_eas_layer(batch_size * aug_factor)
            # Only update the weights of the added layer during training
            optimizer = Optimizer(
                [self.model.decoder.new, self.model.decoder.new_2,
                self.model.decoder.new_bias,
                self.model.decoder.new_bias_2], lr=0.0041,
                weight_decay=1e-6)

            incumbent_solutions = torch.zeros(batch_size, env.problem_size, dtype=torch.int)

        # Optimize lambda
        reward_itr = []
        infeasible_itr = []
        cv_prev = 0    # for PID
        cv_prev2 = 0   # for incremental PID
        I = 0   # for PID
        pid_feedback = 0
        for i in range(self.iterations):
            if self.pid_state_adaptive:
                if infeasible_itr:
                    previous = torch.cat(infeasible_itr, dim=0)
                    previously_feasible = (~previous).any(dim=0).any(dim=-1)
                else:
                    previously_feasible = torch.zeros(batch_size, dtype=torch.bool, device=self.device)
                resolved = previously_feasible.repeat(aug_factor)[:, None, None]
                unresolved_temperature = self.unresolved_temperature
                if self.unresolved_temperature_late is not None and i >= self.temperature_switch_iteration:
                    unresolved_temperature = self.unresolved_temperature_late
                late_phase = (
                    self.unresolved_temperature_late is not None
                    and i >= self.temperature_switch_iteration
                )
                use_aug_scales = (
                    self.unresolved_temperature_aug_scales is not None
                    and (not self.late_temperature_aug_scales_only or late_phase)
                )
                if not use_aug_scales:
                    unresolved_temperature_tensor = torch.full_like(
                        resolved, unresolved_temperature, dtype=torch.float32
                    )
                else:
                    aug_scales = torch.tensor(
                        self.unresolved_temperature_aug_scales,
                        device=self.device,
                        dtype=torch.float32,
                    ).repeat_interleave(batch_size)[:, None, None]
                    unresolved_temperature_tensor = unresolved_temperature * aug_scales
                temperature = torch.where(
                    resolved,
                    torch.full_like(resolved, self.resolved_temperature, dtype=torch.float32),
                    unresolved_temperature_tensor,
                )
            elif self.temperature_aug_schedule is not None:
                temperature = torch.tensor(
                    self.temperature_aug_schedule, device=self.device, dtype=torch.float32
                ).repeat_interleave(batch_size).reshape(aug_factor * batch_size, 1, 1)
            else:
                temperature = 1.0 if self.temperature_schedule is None else self.temperature_schedule[i]
            self.model.set_sampling_temperature(temperature)
            active_model = self.model
            if self.secondary_model is not None and i >= self.secondary_start_iteration:
                active_model = self.secondary_model
            if self.tertiary_model is not None and i >= self.tertiary_start_iteration:
                active_model = self.tertiary_model
            if self.lam_schedule is not None:
                lam = torch.full_like(lam, self.lam_schedule[i])
                if self.pid_form == 'feedforward' and i >= max(1, self.pid_start_iteration):
                    feedback = pid_feedback[:, :, None]
                    if self.pid_aug_count < aug_factor:
                        feedback = feedback.reshape(aug_factor, batch_size, 1, 1)
                        view_mask = torch.zeros_like(feedback)
                        start = self.pid_aug_offset % aug_factor
                        indices = [(start + j) % aug_factor for j in range(self.pid_aug_count)]
                        view_mask[indices] = 1
                        feedback = (feedback * view_mask).reshape(batch_size * aug_factor, 1, 1)
                    if self.pid_only_unresolved and infeasible_itr:
                        previous = torch.cat(infeasible_itr, dim=0)
                        previously_feasible = (~previous).any(dim=0).any(dim=-1)
                        unresolved = (~previously_feasible).repeat(aug_factor)[:, None, None]
                        feedback = feedback * unresolved
                    lam = lam + feedback
                    lam = torch.clamp(lam, min=self.lam_init)
                    if self.lam_max is not None:
                        lam = torch.clamp(lam, max=self.lam_max)
            cv_group = []
            rollout_feasible_group = torch.zeros(
                batch_size * aug_factor, 1, dtype=torch.bool, device=self.device
            )
            for sample_idx in range(sample_size):
                prob_list = torch.zeros(size=(batch_size * aug_factor, env.pomo_size, 0))
                solutions = []

                with torch.no_grad():
                    active_model.pre_forward(reset_state, lam)
                # Stochastic rollout at the current lambda.
                state, reward, done = env.pre_step()
                step = 0
                while not done:
                    if i > 0 and self.eas:
                        incumbent_solutions_expanded = incumbent_solutions.repeat(aug_factor, 1)
                        replay_action = incumbent_solutions_expanded[:, step]
                    else:
                        replay_action = None

                    use_predicted_PI_mask = True if (self.model_params['pip_decoder'] and self.tester_params['use_predicted_PI_mask']) else False

                    if self.eas:
                        selected, prob = self.model(state, pomo=self.env_params["pomo_start"],
                                                                tw_end=env.node_tw_end if self.args.problem in ["TSPTW", "VRPTW", "VRPTWLV"] else None,
                                                                use_predicted_PI_mask=use_predicted_PI_mask, no_sigmoid=True,
                                                                replay_action=replay_action)
                    else:
                        with torch.no_grad():
                            selected, prob = active_model(state, pomo=self.env_params["pomo_start"],
                                                                    tw_end=env.node_tw_end if self.args.problem in ["TSPTW", "VRPTW", "VRPTWLV"] else None,
                                                                    use_predicted_PI_mask=use_predicted_PI_mask, no_sigmoid=True)
                        # shape: (batch, pomo)
                    state, reward, done, infeasible = env.step(selected,
                                                            generate_PI_mask=self.model_params["generate_PI_mask"],
                                                            pip_step=self.tester_params["pip_step"])
                    # The auxiliary PI decoder returns [route_prob, pi_logits],
                    # whereas checkpoints without that decoder return route_prob
                    # directly.  Only route probabilities belong in prob_list.
                    if isinstance(prob, (list, tuple)):
                        prob = prob[0]
                    prob_list = torch.cat((prob_list, prob[:, :, None]), dim=2)
                    solutions.append(selected.unsqueeze(2))
                    step += 1

                # Return
                solutions = torch.cat(solutions, dim=2)
                aug_reward = reward[0].reshape(aug_factor, batch_size, env.pomo_size)
                aug_inf = infeasible.reshape(aug_factor, batch_size, env.pomo_size)
                # shape: (augmentation, batch, pomo)
                reward_itr.append(aug_reward)
                infeasible_itr.append(aug_inf)
                cv_group.append(-reward[1] - reward[2])
                rollout_feasible_group |= (~infeasible).any(dim=1, keepdim=True)
                if sample_idx + 1 < sample_size:
                    reset_state, _, _ = env.reset()

            # Update lambda. Keeping several initial rollouts at lambda=0 gives
            # the distance-focused dynamic policy more than one candidate while
            # preserving the same total rollout budget.
            cv = torch.stack(cv_group, dim=0).min(dim=0).values
            cv = cv.min(1, keepdim=True)[0] if cv.shape[1] > 1 else cv
            if self.pid_form == 'feedforward':
                delta = torch.clamp(cv - cv_prev, min=0)
                I = I + cv
                pid_feedback = self.pid_scale * (
                    self.K_P * cv + self.K_I * I + self.K_D * delta
                )
                cv_prev = cv
            elif self.lam_schedule is not None:
                pass
            elif (i + 1) < self.lam_warmup_rollouts:
                lam = self.lam_init * torch.ones_like(lam)
            else:
                if self.lagrange == "PID":
                    if self.pid_form == 'incremental':
                        if (i + 1) < self.pid_start_iteration:
                            lam = lam.squeeze(-1) + self.lr * cv
                        else:
                            delta = cv - cv_prev
                            second_delta = cv - 2 * cv_prev + cv_prev2
                            correction = self.pid_scale * (
                                self.K_P * delta + self.K_I * cv + self.K_D * second_delta
                            )
                            if self.pid_state_adaptive:
                                previous = torch.cat(infeasible_itr, dim=0)
                                previously_feasible = (~previous).any(dim=0).any(dim=-1)
                                unresolved = (~previously_feasible).repeat(aug_factor)[:, None]
                                gain_scale = torch.where(
                                    unresolved,
                                    torch.ones_like(correction),
                                    torch.full_like(correction, self.resolved_pid_scale),
                                )
                                correction = correction * gain_scale
                            sg_update = self.lr * cv
                            if self.pid_aug_count < aug_factor:
                                correction = correction.reshape(aug_factor, batch_size, 1)
                                sg_update = sg_update.reshape(aug_factor, batch_size, 1)
                                view_mask = torch.zeros_like(correction)
                                start = self.pid_aug_offset % aug_factor
                                indices = [(start + j) % aug_factor for j in range(self.pid_aug_count)]
                                view_mask[indices] = 1
                                correction = (correction * view_mask + sg_update * (1 - view_mask)).reshape(batch_size * aug_factor, 1)
                                sg_update = sg_update.reshape(batch_size * aug_factor, 1)
                            if self.pid_only_unresolved and infeasible_itr:
                                previous = torch.cat(infeasible_itr, dim=0)
                                previously_feasible = (~previous).any(dim=0).any(dim=-1)
                                unresolved = (~previously_feasible).repeat(aug_factor)[:, None]
                                correction = torch.where(unresolved, correction, sg_update)
                            lam = torch.clamp(lam.squeeze(-1) + correction, min=self.lam_init)
                        cv_prev2 = cv_prev
                    else:
                        delta = torch.clamp(cv - cv_prev, min=0)
                        I = I + cv
                        correction = self.pid_scale * (
                            self.K_P * cv + self.K_I * I + self.K_D * delta
                        )
                        if self.pid_gain_aug_schedule is not None:
                            aug_gain = torch.tensor(
                                self.pid_gain_aug_schedule,
                                device=self.device,
                                dtype=correction.dtype,
                            ).repeat_interleave(batch_size)[:, None]
                            correction = correction * aug_gain
                        if self.pid_state_adaptive:
                            previous = torch.cat(infeasible_itr, dim=0)
                            previously_feasible = (~previous).any(dim=0).any(dim=-1)
                            unresolved = (~previously_feasible).repeat(aug_factor)[:, None]
                            state_gain = torch.where(
                                unresolved,
                                torch.ones_like(correction),
                                torch.full_like(correction, self.resolved_pid_scale),
                            )
                            correction = correction * state_gain
                        lam = torch.clamp(correction, min=self.lam_init)
                    # lam = self.K_P * cv + self.K_I * I + self.K_D * delta
                    lam = lam[:, :, None]
                    cv_prev = cv
                elif self.lagrange == "gradient":
                    lam = lam + self.lr * cv[:, :, None]
                elif self.lagrange == "random":
                    upper = self.lam_max if self.lam_max is not None else 2
                    lam = self.lam_init + (upper - self.lam_init) * torch.rand(batch_size * aug_factor, 1, 1)

                if self.lam_max is not None:
                    lam = torch.clamp(lam, max=self.lam_max)
                if self.lam_reset_on_feasible:
                    rollout_feasible = rollout_feasible_group[:, :, None]
                    lam = torch.where(rollout_feasible, self.lam_init * torch.ones_like(lam), lam)
            
            # Reset env
            reset_state, _, _ = env.reset()

            # Efficient active search
            if self.eas:
                # Backward
                weighted_reward_r = reward[0] + lam.squeeze(-1).repeat(1, env.pomo_size) * (reward[1] +  reward[2])  # (batch, pomo)
                weighted_reward = weighted_reward_r[:, :env.pomo_size-1]
                advantage = weighted_reward - weighted_reward.float().mean(dim=1, keepdims=True)  # (batch, pomo)
                log_prob = prob_list.log().sum(dim=2)
                loss_1 = - advantage * log_prob[:, :env.pomo_size-1]  # Minus Sign: To Increase REWARD
                loss_2 = - log_prob[:, env.pomo_size-1].mean()
                # loss = loss_1.mean() + 0.013 * loss_2
                loss = loss_1.mean() + 0.0001 * loss_2
                self.model.zero_grad()
                loss.backward()
                optimizer.step()
            
                # Update incumbent solution
                group_reward = weighted_reward_r.reshape(aug_factor, batch_size, env.pomo_size) 
                reward_g = group_reward.permute(1, 0, 2).reshape(batch_size, -1)
                iter_max_k, iter_best_k = torch.topk(reward_g, k=1, dim=1)
                solutions = solutions.reshape(aug_factor, batch_size, env.pomo_size, -1)
                solutions = solutions.permute(1, 0, 2, 3).reshape(batch_size, aug_factor * env.pomo_size, -1)
                best_solutions_iter = torch.gather(solutions, 1,
                                                    iter_best_k.unsqueeze(2).expand(-1, -1, solutions.shape[2])).squeeze(
                    1)
                incumbent_solutions[:, :best_solutions_iter.shape[1]] = best_solutions_iter

        # Collect results
        aug_factor = aug_factor * self.iterations * sample_size
        aug_reward = torch.cat(reward_itr, dim=0)
        infeasible = torch.cat(infeasible_itr, dim=0)
        infeasible = infeasible.reshape(aug_factor, batch_size, env.pomo_size)  # shape: (augmentation * iteration, batch, pomo)
        no_aug_feasible = (infeasible[0, :, :] == False).any(dim=-1)  # shape: (batch)
        aug_feasible = (infeasible == False).any(dim=0).any(dim=-1)  # shape: (batch)
        
        # Report results
        sol_infeasible_rate = infeasible.sum() / (batch_size * env.pomo_size * aug_factor)
        ins_infeasible_rate = 1. - aug_feasible.sum() / batch_size
        if self.tester_params["fsb_dist_only"]:
            # get feasible results from pomo
            reward_masked = aug_reward.masked_fill(infeasible, -1e10)
            fsb_no_aug = reward_masked[0,:,:].max(dim=1, keepdim=True).values
            no_aug_score_mean = -fsb_no_aug[no_aug_feasible.bool()].mean()
            # shape: (augmentation, batch)
            fsb_aug = reward_masked.max(dim=0).values.max(dim=-1).values
            tour_path = self.tester_params["output_best_tour_path"]
            if tour_path is not None:
                assert env.pomo_size == 1, NotImplementedError("Only support env.pomo_size == 1!")
                best_idx = reward_masked.max(dim=0)[1].squeeze(-1)
                route_list = env.selected_node_list.reshape(aug_factor, batch_size, -1)
                route_list = route_list[best_idx, torch.arange(batch_size)]
                test_data = test_data + tuple(route_list.unsqueeze(0))
                if not os.path.exists(tour_path): # first
                    write_pkl_file(tour_path, test_data)
                else:
                    add_data_to_pkl(tour_path, test_data, env.problem_size)
                    updated_data = read_pkl_file(tour_path, env.problem_size)
                    print("data size: ", updated_data[0].size())

            aug_score_mean = -fsb_aug[aug_feasible.bool()].mean()
            no_aug_score, aug_score = -fsb_no_aug, -fsb_aug
        else:
            max_pomo_reward, _ = aug_reward.max(dim=2)  # get best results from pomo
            # shape: (augmentation, batch)
            no_aug_score = -max_pomo_reward[0, :].float()  # negative sign to make positive value
            no_aug_score_mean = no_aug_score.mean()

            max_aug_pomo_reward, _ = max_pomo_reward.max(dim=0)  # get best results from augmentation
            # shape: (batch,)
            aug_score = -max_aug_pomo_reward.float()  # negative sign to make positive value
            aug_score_mean = aug_score.mean()

        return no_aug_score_mean.item(), aug_score_mean.item(), no_aug_score, aug_score, sol_infeasible_rate, ins_infeasible_rate, no_aug_feasible, aug_feasible
