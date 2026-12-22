import os, random, math, time
import pytz
import argparse
import pprint as pp
from datetime import datetime
from Tester import Tester
from utils import *


def args2dict(args):
    env_params = {"problem_size": args.problem_size, "pomo_size": args.pomo_size, "hardness": args.hardness,
                  "pomo_start":args.pomo_start, "k_sparse": args.k_sparse}

    model_params = {
                    # original parameters in MvMOE for POMO
                    "embedding_dim": args.embedding_dim, "sqrt_embedding_dim": args.sqrt_embedding_dim,
                    "encoder_layer_num": args.encoder_layer_num, "decoder_layer_num": args.decoder_layer_num,
                    "qkv_dim": args.qkv_dim, "head_num": args.head_num, "logit_clipping": args.logit_clipping,
                    "ff_hidden_dim": args.ff_hidden_dim, "norm": args.norm, "norm_loc": args.norm_loc,
                    "eval_type": args.eval_type, "problem": args.problem,
                    # PIP parameters
                    "pip_decoder": args.pip_decoder, "tw_normalize": args.tw_normalize,
                    "decision_boundary": args.decision_boundary, "detach_from_encoder": args.detach_from_encoder,
                    "W_q_sl":args.W_q_sl, "W_out_sl": args.W_out_sl, "W_kv_sl": args.W_kv_sl,
                    "use_ninf_mask_in_sl_MHA": args.use_ninf_mask_in_sl_MHA, "generate_PI_mask": args.generate_PI_mask,
                    }

    tester_params = {"checkpoint": args.checkpoint, "test_episodes": args.test_episodes,
                     "test_batch_size": args.test_batch_size, "sample_size": args.sample_size,
                     "aug_factor": args.aug_factor, "aug_batch_size": args.aug_batch_size,
                     "test_set_path": args.test_set_path, "test_set_opt_sol_path": args.test_set_opt_sol_path,
                     "fsb_dist_only": args.fsb_dist_only, "use_predicted_PI_mask": args.use_predicted_PI_mask,
                     "lazy_pip_model": args.lazy_pip_model, "pip_step": args.pip_step,
                     "k_sparse": args.k_sparse, "output_best_tour_path": args.output_best_tour_path,
                     "lagrange": args.lagrange,
                     "lam_init": args.lam_init, "lr": args.lr,
                     "lam_warmup_rollouts": args.lam_warmup_rollouts,
                     "lam_max": args.lam_max,
                     "lam_reset_on_feasible": args.lam_reset_on_feasible,
                     "lam_schedule": args.lam_schedule,
                     "pid_form": args.pid_form,
                     "pid_scale": args.pid_scale,
                     "temperature_schedule": args.temperature_schedule,
                     "temperature_aug_schedule": args.temperature_aug_schedule,
                     "pid_start_iteration": args.pid_start_iteration,
                     "pid_aug_count": args.pid_aug_count,
                     "pid_aug_offset": args.pid_aug_offset,
                     "pid_only_unresolved": args.pid_only_unresolved,
                     "pid_state_adaptive": args.pid_state_adaptive,
                     "resolved_pid_scale": args.resolved_pid_scale,
                     "unresolved_temperature": args.unresolved_temperature,
                     "resolved_temperature": args.resolved_temperature,
                     "unresolved_temperature_late": args.unresolved_temperature_late,
                     "temperature_switch_iteration": args.temperature_switch_iteration,
                     "unresolved_temperature_aug_scales": args.unresolved_temperature_aug_scales,
                     "late_temperature_aug_scales_only": args.late_temperature_aug_scales_only,
                     "pid_gain_aug_schedule": args.pid_gain_aug_schedule,
                     "output_infeasible_indices_path": args.output_infeasible_indices_path,
                     "secondary_checkpoint": args.secondary_checkpoint,
                     "secondary_start_iteration": args.secondary_start_iteration,
                     "tertiary_checkpoint": args.tertiary_checkpoint,
                     "tertiary_start_iteration": args.tertiary_start_iteration,
                     "iterations": args.iterations, "K_P": args.K_P,
                     "K_I": args.K_I, "K_D": args.K_D,
                     "eas": args.eas}

    return env_params, model_params, tester_params


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Proactive Infeasibility Prevention (PIP) Framework for Routing Problems with Complex Constraints.")
    # env_params
    parser.add_argument('--problem', type=str, default="TSPTW", choices=["TSPTW", "TSPDL", "VRPTW", "VRPTWLV"])
    parser.add_argument('--hardness', type=str, default="hard", choices=["hard", "medium", "easy"], help="Different levels of constraint hardness")
    parser.add_argument('--problem_size', type=int, default=50)
    parser.add_argument('--pomo_size', type=int, default=1, help="the number of start node, should <= problem size")
    parser.add_argument('--pomo_start', type=bool, default=False)
    # model_params
    parser.add_argument('--embedding_dim', type=int, default=128)
    parser.add_argument('--sqrt_embedding_dim', type=float, default=128 ** (1 / 2))
    parser.add_argument('--encoder_layer_num', type=int, default=6, help="the number of MHA in encoder")
    parser.add_argument('--decoder_layer_num', type=int, default=1, help="the number of MHA in decoder")
    parser.add_argument('--qkv_dim', type=int, default=16)
    parser.add_argument('--head_num', type=int, default=8)
    parser.add_argument('--logit_clipping', type=float, default=10)
    parser.add_argument('--ff_hidden_dim', type=int, default=512)
    parser.add_argument('--norm', type=str, default="instance", choices=["batch", "batch_no_track", "instance", "layer", "rezero", "none"])
    parser.add_argument('--norm_loc', type=str, default="norm_last", choices=["norm_first", "norm_last"], help="whether conduct normalization before MHA/FFN/MOE")
    # PIP-D params
    parser.add_argument('--tw_normalize', type=bool, default=True)
    parser.add_argument('--pip_decoder', type=bool, default=False)
    parser.add_argument('--W_q_sl', type=bool, default=False)
    parser.add_argument('--W_out_sl', type=bool, default=False)
    parser.add_argument('--W_kv_sl', type=bool, default=False)
    parser.add_argument('--lazy_pip_model', type=bool, default=False)
    parser.add_argument('--load_which_pip', type=str, default="train_fsb_bsf", choices=["last_epoch", "train_fsb_bsf", "train_infsb_bsf", "train_accuracy_bsf"])
    parser.add_argument('--detach_from_encoder', type=bool, default=False)
    parser.add_argument('--use_ninf_mask_in_sl_MHA', type=bool, default= False)
    # PI masking params
    parser.add_argument('--generate_PI_mask', action='store_true')
    parser.add_argument('--pip_step', type=int, default=1)
    parser.add_argument('--k_sparse', type=int, default=500)
    parser.add_argument('--use_predicted_PI_mask', type=bool, default=False)
    parser.add_argument('--decision_boundary', type=float, default=0.5)
    # Lagrangian params
    parser.add_argument('--lagrange', type=str, default="PID", choices=["PID", "gradient", "random"])
    parser.add_argument('--lam_init', type=float, default=0.1)
    parser.add_argument('--lr', type=float, default=0.5)
    parser.add_argument('--lam_warmup_rollouts', type=int, default=1,
                        help="Number of initial rollouts that keep lambda fixed at lam_init")
    parser.add_argument('--lam_max', type=float, default=None,
                        help="Optional upper bound for adaptive lambda")
    parser.add_argument('--lam_reset_on_feasible', action='store_true',
                        help="Reset an instance's lambda after its current rollout finds a feasible solution")
    parser.add_argument('--lam_schedule', type=str, default=None,
                        help="Comma-separated deterministic lambda values, one per iteration")
    parser.add_argument('--pid_form', type=str, default='positional',
                        choices=['positional', 'incremental', 'feedforward'],
                        help='PID control form; feedforward adds PID feedback to lam_schedule')
    parser.add_argument('--pid_scale', type=float, default=1.0,
                        help='Scale applied to the PID feedback correction')
    parser.add_argument('--temperature_schedule', type=str, default=None,
                        help='Comma-separated positive sampling temperatures, one per iteration')
    parser.add_argument('--temperature_aug_schedule', type=str, default=None,
                        help='Comma-separated positive sampling temperatures, one per augmented view')
    parser.add_argument('--pid_start_iteration', type=int, default=0,
                        help='Zero-based rollout iteration at which PID feedback becomes active')
    parser.add_argument('--pid_aug_count', type=int, default=8,
                        help='Number of augmented views receiving PID feedback (1..aug_factor)')
    parser.add_argument('--pid_aug_offset', type=int, default=0,
                        help='First augmented view receiving PID feedback')
    parser.add_argument('--pid_only_unresolved', action='store_true',
                        help='Apply PID only to instances with no feasible incumbent yet')
    parser.add_argument('--pid_state_adaptive', action='store_true',
                        help='Use pure PID with different gains/temperatures after a feasible incumbent is found')
    parser.add_argument('--resolved_pid_scale', type=float, default=1.0,
                        help='PID correction multiplier after finding a feasible incumbent')
    parser.add_argument('--unresolved_temperature', type=float, default=1.0)
    parser.add_argument('--resolved_temperature', type=float, default=1.0)
    parser.add_argument('--unresolved_temperature_late', type=float, default=None,
                        help='optional higher temperature for still-unresolved instances late in search')
    parser.add_argument('--temperature_switch_iteration', type=int, default=0)
    parser.add_argument('--unresolved_temperature_aug_scales', type=str, default=None,
                        help='comma-separated positive temperature multipliers, one per augmented view')
    parser.add_argument('--late_temperature_aug_scales_only', action='store_true',
                        help='apply augmented-view temperature multipliers only after the late switch')
    parser.add_argument('--pid_gain_aug_schedule', type=str, default=None,
                        help='comma-separated positive PID gain multipliers, one per augmented view')
    parser.add_argument('--output_infeasible_indices_path', type=str, default=None,
                        help='optional text file containing zero-based infeasible instance indices')
    parser.add_argument('--secondary_checkpoint', type=str, default=None,
                        help="Optional second policy used for the final rollout iterations")
    parser.add_argument('--secondary_start_iteration', type=int, default=None,
                        help="Zero-based iteration at which secondary_checkpoint becomes active")
    parser.add_argument('--tertiary_checkpoint', type=str, default=None,
                        help="Optional third policy used for the final rollout iterations")
    parser.add_argument('--tertiary_start_iteration', type=int, default=None,
                        help="Zero-based iteration at which tertiary_checkpoint becomes active")
    parser.add_argument('--K_P', type=float, default=0.1)
    parser.add_argument('--K_I', type=float, default=0.01)
    parser.add_argument('--K_D', type=float, default=1.0)
    parser.add_argument('--iterations', type=int, default=16)
    parser.add_argument('--eas', action='store_true')
    # tester_params
    parser.add_argument('--checkpoint', type=str, default="pretrained/TSPTW/tsptw50_hard/POMO_star_PIP-D/epoch-10000.pt")
    parser.add_argument('--pip_checkpoint', type=str, default=None)
    parser.add_argument('--test_episodes', type=int, default=10000)
    parser.add_argument('--test_batch_size', type=int, default=2500)
    parser.add_argument('--eval_type', type=str, default="argmax", choices=["argmax", "softmax"])
    parser.add_argument('--sample_size', type=int, default=1, help="only activate if eval_type is softmax")
    parser.add_argument('--aug_factor', type=int, default=8, choices=[1, 8], help="whether to use instance augmentation during evaluation")
    parser.add_argument('--aug_batch_size', type=int, default=2500)
    parser.add_argument('--test_set_path', type=str, default=None, help="evaluate on default test dataset if None")
    parser.add_argument('--test_set_opt_sol_path', type=str, default=None, help="evaluate on default test dataset if None")
    parser.add_argument('--fsb_dist_only', type=bool, default=True)
    parser.add_argument('--output_best_tour_path', type=str, default=None)
    # settings (e.g., GPU)
    parser.add_argument('--seed', type=int, default=2024)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument('--gpu_id', type=int, default=0)
    parser.add_argument('--occ_gpu', type=float, default=0., help="occumpy (X)% GPU memory in advance, please use sparingly.")

    args = parser.parse_args()
    if args.test_set_path is None:
        args.test_set_path = f"../../data/{args.problem}/{args.problem.lower()}{args.problem_size}_{args.hardness}.pkl"
    if args.test_set_opt_sol_path is None:
        args.test_set_opt_sol_path = f"../../data/{args.problem}/lkh_{args.problem.lower()}{args.problem_size}_{args.hardness}.pkl"
    pp.pprint(vars(args))
    env_params, model_params, tester_params = args2dict(args)
    seed_everything(args.seed)
    if args.aug_factor != 1:
        args.test_batch_size = args.aug_batch_size
        tester_params['test_batch_size'] = tester_params['aug_batch_size']

    # set log & gpu
    torch.set_printoptions(threshold=1000000)

    if not args.no_cuda and torch.cuda.is_available():
        occumpy_mem(args) if args.occ_gpu != 0. else print(">> No occupation needed")
        args.device = torch.device('cuda', args.gpu_id)
        torch.cuda.set_device(args.gpu_id)
        torch.set_default_tensor_type('torch.cuda.FloatTensor')
    else:
        args.device = torch.device('cpu')
        torch.set_default_tensor_type('torch.FloatTensor')
    print(">> USE_CUDA: {}, CUDA_DEVICE_NUM: {}".format(not args.no_cuda, args.gpu_id))

    # start training
    print(">> Start {} Testing ...".format(args.problem))
    tester = Tester(args=args, env_params=env_params, model_params=model_params, tester_params=tester_params)
    tester.run()
    print(">> Finish {} Testing ...".format(args.problem))
