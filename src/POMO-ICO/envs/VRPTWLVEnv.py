from dataclasses import dataclass
import torch
import os, pickle
import sys
import pdb
import numpy as np
from collections import namedtuple

__all__ = ['VRPTWLVEnv']
dg = sys.modules[__name__]


CAPACITIES = {
        20: 60.,
        50: 150.,
        100: 300.
    }

CVRPTW_SET = namedtuple("CVRPTW_SET",
                        ["depot_loc",    # Depot location
                         "node_loc",     # Node locations
                         "demand",       # demand per node
                         "node_tw"])      # node time windows  
@dataclass
class Reset_State:
    depot_xy: torch.Tensor = None
    # shape: (batch, 1, 2)
    node_xy: torch.Tensor = None
    # shape: (batch, problem, 2)
    node_demand: torch.Tensor = None
    # shape: (batch, problem)
    node_tw_start: torch.Tensor = None
    # shape: (batch, problem)
    node_tw_end: torch.Tensor = None
    # shape: (batch, problem)

@dataclass
class Step_State:
    BATCH_IDX: torch.Tensor = None
    POMO_IDX: torch.Tensor = None
    START_NODE: torch.Tensor = None
    PROBLEM: str = None
    # shape: (batch, pomo)
    selected_count: int = None
    load: torch.Tensor = None
    current_node: torch.Tensor = None
    # shape: (batch, pomo)
    ninf_mask: torch.Tensor = None
    # shape: (batch, pomo, problem)
    finished: torch.Tensor = None
    infeasible: torch.Tensor = None
    # shape: (batch, pomo)
    current_time: torch.Tensor = None
    # shape: (batch, pomo)
    length: torch.Tensor = None
    # shape: (batch, pomo)
    current_coord: torch.Tensor = None
    # shape: (batch, pomo, 2)
    remained_vehicles: torch.Tensor = None
    # shape: (batch, pomo)

class VRPTWLVEnv:
    def __init__(self, **env_params):

        # Const @INIT
        ####################################
        self.problem = "VRPTW"
        self.env_params = env_params
        self.problem_size = env_params['problem_size']
        self.pomo_size = env_params['pomo_size']
        self.device = torch.device('cuda', torch.cuda.current_device()) if 'device' not in env_params.keys() else env_params['device']

        # Const @Load_Problem
        ####################################
        self.batch_size = None
        self.BATCH_IDX = None
        self.POMO_IDX = None
        # IDX.shape: (batch, pomo)
        self.depot_node_xy = None
        # shape: (batch, problem, 2)
        self.depot_node_demand = None
        # shape: (batch, problem)
        self.node_tw_start = None
        # shape: (batch, problem)
        self.node_tw_end = None
        # shape: (batch, problem)
        self.speed = 1.0
        self.max_vehicles = None

        # Dynamic-1
        ####################################
        self.selected_count = None
        self.current_node = None
        # shape: (batch, pomo)
        self.selected_node_list = None
        # shape: (batch, pomo, 0~)
        self.timestamps = None
        self.timeout_list = None
        # shape: (batch, pomo, 0~)
        self.loadstamps = None
        self.demandout_list = None
        # shape: (batch, pomo, 0~)
        
        # Dynamic-2
        ####################################
        self.at_the_depot = None
        # shape: (batch, pomo)
        self.load = None
        # shape: (batch, pomo)
        self.visited_ninf_flag = None
        # shape: (batch, pomo, problem)
        self.ninf_mask = None
        # shape: (batch, pomo, problem)
        self.finished = None
        # shape: (batch, pomo)
        self.infeasible = None
        # shape: (batch, pomo)
        self.current_time = None
        # shape: (batch, pomo)
        self.length = None
        # shape: (batch, pomo)
        self.current_coord = None
        # shape: (batch, pomo, 2)
        self.remained_vehicles = None

        # states to return
        ####################################
        self.reset_state = Reset_State()
        self.step_state = Step_State()

    def keep_problems(self, inf_idx):
        return (self.depot_xy[inf_idx], self.node_xy[inf_idx], self.node_demand[inf_idx], self.node_tw_start[inf_idx], self.node_tw_end[inf_idx])
    
    def load_problems(self, batch_size=None, problems=None, inf_dict=None, aug_factor=1, normalize=True):
        if inf_dict is not None:
            batch_size = batch_size - len(inf_dict['idx'])
        if problems is not None:
            depot_xy, node_xy, node_demand, tw_start, tw_end = problems
        else:
            depot_xy, node_xy, node_demand, tw_start, tw_end = get_random_problems(batch_size, self.problem_size, load_path=load_path)

        if normalize:
            # Normalize as in DPDP (Kool et. al)
            loc_factor = 100
            node_xy = node_xy / loc_factor  # Normalize
            depot_xy = depot_xy / loc_factor
            # Normalize same as coordinates to keep unit the same, not that these values do not fall in range [0,1]!
            # Todo: should we additionally normalize somehow, e.g. by expected makespan/tour length?
            tw_start = tw_start / loc_factor
            tw_end = tw_end / loc_factor
            # Upper bound for depot = max(node ub + dist to depot), to make this tight
            tw_end[:, 0] = (torch.cdist(depot_xy, node_xy).squeeze(1) + tw_end[:, 1:]).max(dim=-1)[0]
            # nodes_timew = nodes_timew / nodes_timew[0, 1]
        
        self.batch_size = node_xy.size(0)
        
        if aug_factor > 1:
            if aug_factor == 8:
                self.batch_size = self.batch_size * 8
                depot_xy = self.augment_xy_data_by_8_fold(depot_xy)
                node_xy = self.augment_xy_data_by_8_fold(node_xy)
                node_demand = node_demand.repeat(8, 1)
                tw_start = tw_start.repeat(8, 1)
                tw_end = tw_end.repeat(8, 1)
            else:
                raise NotImplementedError

        self.depot_xy = depot_xy
        self.node_xy = node_xy
        self.node_demand = node_demand
        self.node_tw_start = tw_start
        # shape: (batch, problem)
        self.node_tw_end = tw_end
        # shape: (batch, problem)

        self.BATCH_IDX = torch.arange(self.batch_size)[:, None].expand(self.batch_size, self.pomo_size)
        self.POMO_IDX = torch.arange(self.pomo_size)[None, :].expand(self.batch_size, self.pomo_size)

        self.reset_state.depot_xy = depot_xy
        self.reset_state.node_xy = node_xy
        self.reset_state.node_demand = node_demand
        self.reset_state.node_tw_start = tw_start[:, 1:]
        self.reset_state.node_tw_end = tw_end[:, 1:]    # exclude depot

        # keep optimizing infeasible instances
        if inf_dict is not None:
            kept_depot_xy, kept_node_xy, kept_demand, kept_tw_start, kept_tw_end = inf_dict["kept_ins"]
            inf_idx = inf_dict["idx"]
            # only update instances with feasible solutions
            self.depot_xy[inf_idx] = kept_depot_xy
            self.node_xy[inf_idx] = kept_node_xy
            self.node_demand[inf_idx] = kept_demand
            self.node_tw_start[inf_idx] = kept_tw_start
            self.node_tw_end[inf_idx] = kept_tw_end

            self.reset_state.depot_xy[inf_idx] = kept_depot_xy
            self.reset_state.node_xy[inf_idx] = kept_node_xy
            self.reset_state.node_demand[inf_idx] = kept_demand
            self.reset_state.node_tw_start[inf_idx] = kept_tw_start[:, 1:]
            self.reset_state.node_tw_end[inf_idx] = kept_tw_end[:, 1:]
        
        self.depot_node_xy = torch.cat((self.depot_xy, self.node_xy), dim=1)
        # shape: (batch, problem, 2)
        depot_demand = torch.zeros(size=(self.batch_size, 1))
        # shape: (batch, 1)
        self.depot_node_demand = torch.cat((depot_demand, self.node_demand), dim=1)
        # shape: (batch, problem)
        self.max_vehicles = torch.ceil(self.depot_node_demand.sum(dim=-1))[:, None]
        # shape: (batch, 1)
        
        self.step_state.BATCH_IDX = self.BATCH_IDX
        self.step_state.POMO_IDX = self.POMO_IDX
        self.step_state.START_NODE = torch.arange(start=1, end=self.pomo_size + 1)[None, :].expand(self.batch_size, -1).to(self.device)
        self.step_state.PROBLEM = self.problem
        

    def reset(self):
        self.selected_count = 0
        self.current_node = None
        # shape: (batch, pomo)
        self.selected_node_list = torch.zeros((self.batch_size, self.pomo_size, 0), dtype=torch.long)
        # shape: (batch, pomo, 0~)

        self.at_the_depot = torch.ones(size=(self.batch_size, self.pomo_size), dtype=torch.bool)
        # shape: (batch, pomo)
        self.load = torch.ones(size=(self.batch_size, self.pomo_size))
        # shape: (batch, pomo)
        self.remained_vehicles = self.max_vehicles.clone().repeat(1, self.pomo_size)
        # shape: (batch, pomo)
        self.visited_ninf_flag = torch.zeros(size=(self.batch_size, self.pomo_size, self.problem_size))
        # shape: (batch, pomo, problem)
        self.ninf_mask = torch.zeros(size=(self.batch_size, self.pomo_size, self.problem_size))
        # shape: (batch, pomo, problem)
        self.loadstamps = torch.zeros((self.batch_size, self.pomo_size, 0)).to(self.device)
        self.demandout_list = torch.zeros((self.batch_size, self.pomo_size, 0)).to(self.device)
        # shape: (batch, pomo, 0~)
        self.timestamps = torch.zeros((self.batch_size, self.pomo_size, 0)).to(self.device)
        self.timeout_list = torch.zeros((self.batch_size, self.pomo_size, 0)).to(self.device)
        self.finished = torch.zeros(size=(self.batch_size, self.pomo_size), dtype=torch.bool)
        # shape: (batch, pomo)
        self.infeasible = torch.zeros(size=(self.batch_size, self.pomo_size), dtype=torch.bool).to(self.device)
        # shape: (batch, pomo)
        self.current_time = torch.zeros(size=(self.batch_size, self.pomo_size)).to(self.device)
        # shape: (batch, pomo)
        self.length = torch.zeros(size=(self.batch_size, self.pomo_size)).to(self.device)
        # shape: (batch, pomo)
        self.current_coord = self.depot_xy  # depot
        # shape: (batch, pomo, 2)

        reward = None
        done = False
        return self.reset_state, reward, done

    def pre_step(self):
        self.step_state.selected_count = self.selected_count
        self.step_state.load = self.load
        self.step_state.current_node = self.current_node
        self.step_state.ninf_mask = self.ninf_mask
        self.step_state.finished = self.finished
        self.step_state.infeasible = self.infeasible
        self.step_state.current_time = self.current_time
        self.step_state.length = self.length
        self.step_state.current_coord = self.current_coord
        
        reward = None
        done = False
        return self.step_state, reward, done

    def step(self, selected, generate_PI_mask=False, use_predicted_PI_mask=False, pip_step=1):
        # selected.shape: (batch, pomo)

        # Dynamic-1
        ####################################
        self.selected_count += 1
        self.current_node = selected
        # shape: (batch, pomo)
        self.selected_node_list = torch.cat((self.selected_node_list, self.current_node[:, :, None]), dim=2)
        # shape: (batch, pomo, 0~)

        # Dynamic-2
        ####################################
        current_coord = self.depot_node_xy[torch.arange(self.batch_size)[:, None], selected]
        # shape: (batch, pomo, 2)
        new_length = (current_coord - self.current_coord).norm(p=2, dim=-1)
        # shape: (batch, pomo)
        self.length = self.length + new_length
        self.current_coord = current_coord
        
        # Dynamic-3
        ####################################
        self.at_the_depot = (selected == 0)

        demand_list = self.depot_node_demand[:, None, :].expand(self.batch_size, self.pomo_size, -1)
        # shape: (batch, pomo, problem)
        gathering_index = selected[:, :, None]
        # shape: (batch, pomo, 1)
        selected_demand = demand_list.gather(dim=2, index=gathering_index).squeeze(dim=2)
        # shape: (batch, pomo)
        
        # record the demandout
        self.loadstamps = torch.cat((self.loadstamps, self.load[:, :, None]), dim=2)
        total_demandout = self.load - selected_demand
        total_demandout = torch.where(total_demandout >= 0, torch.zeros_like(total_demandout), total_demandout)
        self.demandout_list = torch.cat((self.demandout_list, total_demandout[:, :, None]), dim=2)
        
        self.load -= selected_demand
        self.load[self.at_the_depot] = 1 # refill loaded at the depot
        
        self.visited_ninf_flag[self.BATCH_IDX, self.POMO_IDX, selected] = float('-inf')
        # shape: (batch, pomo, problem)
        self.visited_ninf_flag[:, :, 0][~self.at_the_depot] = 0  # depot is considered unvisited, unless you are AT the depot

        # limited vehicles. If vehicles are run out, agent can not visit the depot except the last step (see the finish)
        self.remained_vehicles[self.at_the_depot] += -1
        self.visited_ninf_flag[:, :, 0][self.remained_vehicles <= 0] = float('-inf')
        
        ninf_mask_demand = self.visited_ninf_flag.clone()
        round_error_epsilon = 0.00001
        demand_too_large = self.load[:, :, None] + round_error_epsilon < demand_list
        # shape: (batch, pomo, problem)
        ninf_mask_demand[demand_too_large] = float('-inf')
        # shape: (batch, pomo, problem)
        
        # new infeasible in capacity constraint
        newly_infeasible_demand = (((self.visited_ninf_flag == 0).int() + (ninf_mask_demand == float('-inf')).int()) == 2).any(dim=2)
        
        # if all nodes violates capacity constraint, unmask the nodes for free selection
        all_infsb = ((ninf_mask_demand == float('-inf')).all(dim=-1)).unsqueeze(-1).expand(-1, -1, self.problem_size)
        ninf_mask_demand = torch.where(all_infsb, self.visited_ninf_flag, ninf_mask_demand)
        
        # Dynamic-4
        ####################################
        # wait until time window starts
        self.current_time = torch.max(self.current_time + new_length / self.speed,
                                       self.node_tw_start[torch.arange(self.batch_size)[:, None], selected])
        # shape: (batch, pomo)
        self.timestamps = torch.cat((self.timestamps, self.current_time[:, :, None]), dim=2)
        # shape: (batch, pomo, 0~)
        
        # time window constraint
        #   current_time: the end time of serving the current node
        #   max(current_time + travel_time, tw_start) or current_time + travel_time <= tw_end
        ninf_mask_time = self.visited_ninf_flag.clone()
        round_error_epsilon = 0.00001
        next_arrival_time = torch.max(self.current_time[:, :, None] + (self.current_coord[:, :, None, :] - self.depot_node_xy[:, None, :, :].expand(-1, self.pomo_size, -1, -1)).norm(p=2, dim=-1) / self.speed,
                                 self.node_tw_start[:, None, :].expand(-1, self.pomo_size, -1))
        out_of_tw = next_arrival_time > self.node_tw_end[:, None, :].expand(-1, self.pomo_size, -1) + round_error_epsilon
        # shape: (batch, pomo, problem)
        ninf_mask_time[out_of_tw] = float('-inf')
        
        # timeout value of the selected node = current time - tw_end
        total_timeout = self.current_time - self.node_tw_end[torch.arange(self.batch_size)[:, None], selected]
        # negative value means current time < tw_end, turn it into 0
        total_timeout = torch.where(total_timeout<0, torch.zeros_like(total_timeout), total_timeout)
        # shape: (batch, pomo)
        self.timeout_list = torch.cat((self.timeout_list, total_timeout[:, :, None]), dim=2)
        
        # new infeasible in time window constraint
        newly_infeasible_time = (((self.visited_ninf_flag == 0).int() + (ninf_mask_time == float('-inf')).int()) == 2).any(dim=2)
        
        # if all nodes violates time window constraint, unmask the nodes for free selection
        all_infsb = ((ninf_mask_time == float('-inf')).all(dim=-1)).unsqueeze(-1).expand(-1, -1, self.problem_size)
        ninf_mask_time = torch.where(all_infsb, self.visited_ninf_flag, ninf_mask_time)

        # merge two masks. If all the nodes are masked, only use ninf_mask_demand
        self.ninf_mask = ninf_mask_time + ninf_mask_demand
        all_infsb = ((self.ninf_mask == float('-inf')).all(dim=-1)).unsqueeze(-1).expand(-1, -1, self.problem_size)
        self.ninf_mask = torch.where(all_infsb, ninf_mask_demand, self.ninf_mask)
        
        # count finished
        newly_finished = (self.visited_ninf_flag == float('-inf')).all(dim=2)
        # shape: (batch, pomo)
        self.finished = self.finished + newly_finished
        # shape: (batch, pomo)
        
        # infeasible number increments
        self.infeasible = self.infeasible + newly_infeasible_demand + newly_infeasible_time
        # do not mask depot for finished episode.
        self.ninf_mask[:, :, 0][self.finished] = 0

        self.step_state.selected_count = self.selected_count
        self.step_state.load = self.load
        self.step_state.current_node = self.current_node
        self.step_state.ninf_mask = self.ninf_mask
        self.step_state.finished = self.finished
        self.step_state.infeasible = self.infeasible
        self.step_state.current_time = self.current_time
        self.step_state.length = self.length
        self.step_state.current_coord = self.current_coord
        self.step_state.remained_vehicles = self.remained_vehicles

        # returning values
        done = self.finished.all()
        if done:
            dist_reward = -self._get_travel_distance() # note the minus sign

            # add constraint violation of time window and capacity
            total_timeout_reward = -self.timeout_list.sum(dim=-1) + self.demandout_list.sum(dim=-1) 
            timeout_nodes_reward = -torch.where(self.timeout_list>0, torch.ones_like(self.timeout_list), self.timeout_list).sum(-1).int() - torch.where(self.demandout_list<0, torch.ones_like(self.demandout_list), self.demandout_list).sum(-1).int()
            reward = [dist_reward, total_timeout_reward, timeout_nodes_reward]
            infeasible = self.infeasible
        else:
            reward = None
            infeasible = 0.

        return self.step_state, reward, done, infeasible

    def _get_travel_distance(self):
        depot_node_xy =self.depot_node_xy

        gathering_index = self.selected_node_list[:, :, :, None].expand(-1, -1, -1, 2)
        # shape: (batch, pomo, selected_list_length, 2)
        all_xy = depot_node_xy[:, None, :, :].expand(-1, self.pomo_size, -1, -1)
        # shape: (batch, pomo, problem, 2)

        ordered_seq = all_xy.gather(dim=2, index=gathering_index)
        # shape: (batch, pomo, selected_list_length, 2)

        rolled_seq = ordered_seq.roll(dims=2, shifts=-1)
        segment_lengths = ((ordered_seq-rolled_seq)**2).sum(3).sqrt()
        # shape: (batch, pomo, selected_list_length)

        travel_distances = segment_lengths.sum(2)
        # shape: (batch, pomo)
        return travel_distances
    
    def get_random_problems(self, batch_size, problem_size, coord_factor=100, max_tw_size=100):

        data_tuple = generate_cvrptw_data(size=batch_size, graph_size=problem_size, time_factor=problem_size*55)
        depot_xy = torch.tensor(data_tuple.depot_loc).float()
        node_xy = torch.tensor(data_tuple.node_loc).float()
        node_demand = torch.tensor(data_tuple.demand).float()
        time_windows = torch.tensor(data_tuple.node_tw).float()

        return depot_xy, node_xy, node_demand, time_windows[:,:,0], time_windows[:,:,1]

    def augment_xy_data_by_8_fold(self, xy_data):
        # xy_data.shape: (batch, N, 2)

        x = xy_data[:, :, [0]]
        y = xy_data[:, :, [1]]
        # x,y shape: (batch, N, 1)

        dat1 = torch.cat((x, y), dim=2)
        dat2 = torch.cat((1 - x, y), dim=2)
        dat3 = torch.cat((x, 1 - y), dim=2)
        dat4 = torch.cat((1 - x, 1 - y), dim=2)
        dat5 = torch.cat((y, x), dim=2)
        dat6 = torch.cat((1 - y, x), dim=2)
        dat7 = torch.cat((y, 1 - x), dim=2)
        dat8 = torch.cat((1 - y, 1 - x), dim=2)

        aug_xy_data = torch.cat((dat1, dat2, dat3, dat4, dat5, dat6, dat7, dat8), dim=0)
        # shape: (8*batch, N, 2)

        return aug_xy_data
    
    def generate_dataset(self, num_samples, problem_size, path):
        data = self.get_random_problems(num_samples, problem_size)
        dataset = [attr.cpu().tolist() for attr in data]
        filedir = os.path.split(path)[0]
        if not os.path.isdir(filedir):
            os.makedirs(filedir)
        with open(path, 'wb') as f:
            pickle.dump(list(zip(*dataset)), f, pickle.HIGHEST_PROTOCOL)
        print("Save TSPTW dataset to {}".format(path))

    def load_dataset(self, path, offset=0, num_samples=10000, disable_print=True):
        assert os.path.splitext(path)[1] == ".pkl", "Unsupported file type (.pkl needed)."
        with open(path, 'rb') as f:
            data = pickle.load(f)[offset: offset+num_samples]
            if not disable_print:
                print(">> Load {} data ({}) from {}".format(len(data), type(data), path))
        depot_xy, node_xy, demand, tw_start, tw_end = [i[0] for i in data], [i[1] for i in data], [i[2] for i in data], [i[3] for i in data], [i[4] for i in data]
        depot_xy, node_xy, demand, tw_start, tw_end = torch.Tensor(depot_xy), torch.Tensor(node_xy), torch.Tensor(demand), torch.Tensor(tw_start), torch.Tensor(tw_end)

        data = (depot_xy, node_xy, demand, tw_start, tw_end)
        return data
    
def gen_tw(size, graph_size, time_factor, dura_region, rnds):
    """
    Copyright (c) 2020 Jonas K. Falkner
    Copy from https://github.com/jokofa/JAMPR/blob/master/data_generator.py
    """

    service_window = int(time_factor * 2)

    horizon = np.zeros((size, graph_size, 2))
    horizon[:] = [0, service_window]

    # sample earliest start times
    tw_start = rnds.randint(horizon[..., 0], horizon[..., 1] / 2)
    tw_start[:, 0] = 0

    # calculate latest start times b, which is
    # tw_start + service_time_expansion x normal random noise, all limited by the horizon
    # and combine it with tw_start to create the time windows
    epsilon = rnds.uniform(dura_region[0], dura_region[1], (tw_start.shape))
    duration = np.around(time_factor * epsilon)
    duration[:, 0] = service_window
    tw_end = np.minimum(tw_start + duration, horizon[..., 1]).astype(int)

    tw = np.concatenate([tw_start[..., None], tw_end[..., None]], axis=2).reshape(size, graph_size, 2)

    return tw

def generate_cvrptw_data(size, 
                         graph_size,  rnds=None,
                         time_factor=100.0,
                         loc_factor=100):
    """Generate data for CVRP-TW

    Args:
        size (int): size of dataset
        graph_size (int): size of problem
        rnds : numpy random state
        time_factor (float): value to map from distances in [0, 1] to time units (transit times)

    Returns:
        List of CVRP-TW instances wrapped in named tuples
    """
    rnds = np.random if rnds is None else rnds

    # sample locations
    dloc = rnds.uniform(size=(size, 1, 2)) * loc_factor # depot location
    nloc = rnds.uniform(size=(size, graph_size - 1, 2)) * loc_factor  # node locations

    tw = gen_tw(size, graph_size, time_factor, [.1, .2], rnds)  # hard constraints
    demand = rnds.randint(1, 10, size=(size, graph_size - 1)) / CAPACITIES[graph_size]

    return CVRPTW_SET(depot_loc=dloc,
                      node_loc=nloc,
                      demand=demand,
                      node_tw=tw)