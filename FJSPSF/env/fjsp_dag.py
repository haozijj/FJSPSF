import sys
import gym
import torch
import json

from dataclasses import dataclass
from env.load_data3 import load_fjs, nums_detec
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import random
import copy
from utils.my_utils import read_json, write_json


@dataclass
class EnvState:
    '''
    Class for the state of the environment
    '''
    # static
    opes_appertain_batch: torch.Tensor = None    # Job IDs that operations belong to, shape (batch_size, num_opes)
    ope_pre_adj_batch: torch.Tensor = None       # Precedence adjacency matrix for operations, shape (batch_size, num_opes, num_opes)
    ope_sub_adj_batch: torch.Tensor = None       # Successor adjacency matrix for operations, shape (batch_size, num_opes, num_opes)
    end_ope_biases_batch: torch.Tensor = None    # Index of the last operation for each job, shape (batch_size, num_jobs)
    nums_opes_batch: torch.Tensor = None         # Total number of operations for each instance, shape (batch_size)

    # dynamic
    batch_idxes: torch.Tensor = None            # Batch indices representing unfinished instances, shape (batch_size)
    feat_opes_batch: torch.Tensor = None        # Operation feature matrix, shape (batch_size, ope_feat_dim, num_opes)
    feat_mas_batch: torch.Tensor = None         # Machine feature matrix, shape (batch_size, ma_feat_dim, num_mas)
    proc_times_batch: torch.Tensor = None       # Processing time matrix, shape (batch_size, num_opes, num_mas)
    ope_ma_adj_batch: torch.Tensor = None       # Operation-machine relationship matrix, shape (batch_size, num_opes, num_mas)
    time_batch:  torch.Tensor = None             # Current time, shape (batch_size)

    mask_job_procing_batch: torch.Tensor = None # Mask for jobs being processed, shape (batch_size, num_jobs, max_parallel_opes)
    mask_job_finish_batch: torch.Tensor = None  # Mask for completed jobs, shape (batch_size, num_jobs, max_parallel_opes)
    mask_ma_procing_batch: torch.Tensor = None  # Mask for machines being processed, shape (batch_size, num_mas)
    ope_step_batch: torch.Tensor = None         # Index of the current operation to be processed for each job, shape (batch_size, num_jobs, max_parallel_opes)

    def update(self, batch_idxes, feat_opes_batch, feat_mas_batch, proc_times_batch, ope_ma_adj_batch,
               mask_job_procing_batch, mask_job_finish_batch, mask_ma_procing_batch, ope_step_batch, time):
        self.batch_idxes = batch_idxes
        self.feat_opes_batch = feat_opes_batch
        self.feat_mas_batch = feat_mas_batch
        self.proc_times_batch = proc_times_batch
        self.ope_ma_adj_batch = ope_ma_adj_batch

        self.mask_job_procing_batch = mask_job_procing_batch
        self.mask_job_finish_batch = mask_job_finish_batch
        self.mask_ma_procing_batch = mask_ma_procing_batch
        self.ope_step_batch = ope_step_batch
        self.time_batch = time

def convert_feat_job_2_ope(feat_job_batch, opes_appertain_batch):
    '''
    Convert job features into operation features (such as dimension)
    '''
    return feat_job_batch.gather(1, opes_appertain_batch)

class FJSPEnv(gym.Env):
    '''
    FJSP environment
    '''
    def __init__(self, case, env_paras, data_source='case'):
        '''
        :param case: The instance generator or the addresses of the instances
        :param env_paras: A dictionary of parameters for the environment
        :param data_source: Indicates that the instances came from a generator or files
        '''

        # load paras
        # static
        self.show_mode = env_paras["show_mode"]  # Result display mode (deprecated in the final experiment)
        self.batch_size = env_paras["batch_size"]  # Number of parallel instances during training
        self.num_jobs = env_paras["num_jobs"]  # Number of jobs
        self.num_mas = env_paras["num_mas"]  # Number of machines
        self.paras = env_paras  # Parameters
        self.device = env_paras["device"]  # Computing device for PyTorch
        # load instance
        num_data = 10  # The amount of data extracted from instance
        tensors = [[] for _ in range(num_data)]
        self.num_opes = 0
        self.max_parallel_opes = 1
        lines = []
        if data_source=='case':  # Generate instances through a generator
            for i in range(self.batch_size):
                lines.append(case.generate_instance())  # Generate and save instance
                num_jobs, num_mas, num_opes, max_parallel_ope = nums_detec(lines[i])
                # Record the maximum number of operations among parallel instances
                self.num_opes = max(self.num_opes, num_opes)
                self.max_parallel_opes = max(self.max_parallel_opes, max_parallel_ope)
        else:  # Load instances from JSON files
            for i in range(self.batch_size):
                with open(case[i], 'r') as file_object:
                    line = file_object.readlines()
                    lines.append(line)
                num_jobs, num_mas, num_opes, max_parallel_ope = nums_detec(lines[i])
                self.num_opes = max(self.num_opes, num_opes)
                self.max_parallel_opes = max(self.max_parallel_opes, max_parallel_ope)
        # load feats
        for i in range(self.batch_size):
            load_data = load_fjs(lines[i], num_mas, self.num_opes, self.max_parallel_opes)
            for j in range(num_data):
                tensors[j].append(load_data[j])

        # dynamic feats
        # shape: (batch_size, num_opes, num_mas)
        self.proc_times_batch = torch.stack(tensors[0], dim=0)
        # shape: (batch_size, num_opes, num_mas)
        self.ope_ma_adj_batch = torch.stack(tensors[1], dim=0).long()
        # shape: (batch_size, num_opes, num_opes), for calculating the cumulative amount along the path of each job
        # self.cal_cumul_adj_batch = torch.stack(tensors[7], dim=0).float()

        # static feats
        # shape: (batch_size, num_opes, num_opes)
        self.ope_pre_adj_batch = torch.stack(tensors[2], dim=0)
        # shape: (batch_size, num_opes, num_opes)
        self.ope_sub_adj_batch = torch.stack(tensors[3], dim=0)
        # shape: (batch_size, num_opes), represents the mapping between operations and jobs
        self.opes_appertain_batch = torch.stack(tensors[4], dim=0).long()
        # shape: (batch_size, num_jobs), the id of the first operation of each job
        self.num_ope_biases_batch = torch.stack(tensors[5], dim=0).long()
        # shape: (batch_size, num_jobs), the number of operations for each job
        self.nums_ope_batch = torch.stack(tensors[6], dim=0).long()
        # shape: (batch_size, num_jobs), the id of the last operation of each job
        self.end_ope_biases_batch = torch.stack(tensors[8], dim=0).long()
        # shape: (batch_size), the number of operations for each instance
        self.nums_opes = torch.sum(self.nums_ope_batch, dim=1)
        self.end_ope_max_batch = torch.stack(tensors[9], dim=0).long()

        # dynamic variable
        self.batch_idxes = torch.arange(self.batch_size)  # Uncompleted instances
        self.time = torch.zeros(self.batch_size)  # Current time of the environment
        self.N = torch.zeros(self.batch_size).int()  # Count scheduled operations
        # Determine the maximum number of parallel operations (can be analyzed from data)
        # self.max_parallel_opes = max_parallel_ope  # Set according to actual situation
        
        
        # Initialize processable operations for each job
        # self.ope_step_batch = copy.deepcopy(self.num_ope_biases_batch).unsqueeze(-1).repeat(1, 1, self.max_parallel_opes)
        self.ope_step_batch = torch.stack(tensors[7], dim=0).long()


        # Completed operations mask
        self.selected_mask = torch.zeros(
            (self.batch_size, self.num_opes), 
            dtype=torch.bool,
            device=self.device
        )
        # self.initialize_schedulable_mask()  # Initially only nodes with in-degree=0 are schedulable
        '''
        features, dynamic
            ope:
                Status
                Number of neighboring machines
                Processing time
                Number of unscheduled operations in the job
                Job completion time
                Start time
            ma:
                Number of neighboring operations
                Available time
                Utilization
        '''
        # Generate raw feature vectors
        feat_opes_batch = torch.zeros(size=(self.batch_size, self.paras["ope_feat_dim"], self.num_opes))
        feat_mas_batch = torch.zeros(size=(self.batch_size, self.paras["ma_feat_dim"], num_mas))
        # Dimension 1: Number of available machines
        feat_opes_batch[:, 1, :] = torch.count_nonzero(self.ope_ma_adj_batch, dim=2)
        # Dimension 2: Average processing time
        feat_opes_batch[:, 2, :] = torch.sum(self.proc_times_batch, dim=2).div(feat_opes_batch[:, 1, :] + 1e-9)
        # Dimension 3: Total number of operations in the belonging job
        feat_opes_batch[:, 3, :] = convert_feat_job_2_ope(self.nums_ope_batch, self.opes_appertain_batch)
        # Dimension 5: Earliest possible start time of the operation
        feat_opes_batch[:, 5, :] = self.compute_earliest_start_times(feat_opes_batch[:, 2, :])

        # end_time_batch = (feat_opes_batch[:, 5, :] +
        #                   feat_opes_batch[:, 2, :]).gather(1, self.end_ope_biases_batch)
        end_time_batch = self.get_job_max_end_times(feat_opes_batch, self.end_ope_biases_batch)
        # Dimension 4: Estimated completion time of the job
        feat_opes_batch[:, 4, :] = convert_feat_job_2_ope(end_time_batch, self.opes_appertain_batch)
        # Dimension 6: Number of predecessors for each operation
        feat_opes_batch[:, 6, :] = torch.sum(self.ope_pre_adj_batch, dim=1)
        # Dimension 7: Number of successors for each operation
        feat_opes_batch[:, 7, :] = torch.sum(self.ope_sub_adj_batch, dim=1)

        # Dimension 0: Number of processable operations
        feat_mas_batch[:, 0, :] = torch.count_nonzero(self.ope_ma_adj_batch, dim=1)
        self.feat_opes_batch = feat_opes_batch
        self.feat_mas_batch = feat_mas_batch

        # Masks of current status, dynamic
        # shape: (batch_size, num_jobs), True for jobs in process
        self.mask_job_procing_batch = torch.full(size=(self.batch_size, num_jobs, self.max_parallel_opes), dtype=torch.bool, fill_value=False)
        # self.mask_job_procing_batch = (self.ope_step_batch == -1)
        # shape: (batch_size, num_jobs), True for completed jobs
        self.mask_job_finish_batch = torch.full(size=(self.batch_size, num_jobs, self.max_parallel_opes), dtype=torch.bool, fill_value=False)
        # shape: (batch_size, num_mas), True for machines in process
        self.mask_ma_procing_batch = torch.full(size=(self.batch_size, num_mas), dtype=torch.bool, fill_value=False)
        self.finished_opes = torch.full(size=(self.batch_size, self.num_opes), dtype=torch.bool, fill_value=False)
        self.mask_repetition = self.mark_first_occurrences_batch(self.ope_step_batch)
        # Remove duplicate actions
        self.mask_job_procing_batch = self.mask_job_procing_batch | (~self.mask_repetition)
        '''
        Partial Schedule (state) of jobs/operations, dynamic
            Status
            Allocated machines
            Start time
            End time
        '''
        self.schedules_batch = torch.zeros(size=(self.batch_size, self.num_opes, 4))
        self.schedules_batch[:, :, 2] = feat_opes_batch[:, 5, :]
        self.schedules_batch[:, :, 3] = feat_opes_batch[:, 5, :] + feat_opes_batch[:, 2, :]
        '''
        Partial Schedule (state) of machines, dynamic
            idle
            available_time
            utilization_time
            id_ope
        '''
        self.machines_batch = torch.zeros(size=(self.batch_size, self.num_mas, 4))
        self.machines_batch[:, :, 0] = torch.ones(size=(self.batch_size, self.num_mas))

        self.makespan_batch = torch.max(self.feat_opes_batch[:, 4, :], dim=1)[0]  # shape: (batch_size)
        self.done_batch = self.mask_job_finish_batch.all(dim=(1, 2))  # shape: (batch_size)

        self.state = EnvState(batch_idxes=self.batch_idxes,
                              feat_opes_batch=self.feat_opes_batch, feat_mas_batch=self.feat_mas_batch,
                              proc_times_batch=self.proc_times_batch, ope_ma_adj_batch=self.ope_ma_adj_batch,
                              ope_pre_adj_batch=self.ope_pre_adj_batch, ope_sub_adj_batch=self.ope_sub_adj_batch,
                              mask_job_procing_batch=self.mask_job_procing_batch,
                              mask_job_finish_batch=self.mask_job_finish_batch,
                              mask_ma_procing_batch=self.mask_ma_procing_batch,
                              opes_appertain_batch=self.opes_appertain_batch,
                              ope_step_batch=self.ope_step_batch,
                              end_ope_biases_batch=self.end_ope_biases_batch,
                              time_batch=self.time, nums_opes_batch=self.nums_opes)

        # Save initial data for reset
        self.old_proc_times_batch = copy.deepcopy(self.proc_times_batch)
        self.old_ope_ma_adj_batch = copy.deepcopy(self.ope_ma_adj_batch)
        # self.old_cal_cumul_adj_batch = copy.deepcopy(self.cal_cumul_adj_batch)
        self.old_feat_opes_batch = copy.deepcopy(self.feat_opes_batch)
        self.old_feat_mas_batch = copy.deepcopy(self.feat_mas_batch)
        self.old_state = copy.deepcopy(self.state)
        self.old_ope_step_batch = copy.deepcopy(self.ope_step_batch)
        self.old_mask_repetition = copy.deepcopy(self.mask_repetition)

    def step(self, actions):
        '''
        Environment transition function
        '''
        opes = actions[0, :]
        mas = actions[1, :]
        jobs = actions[2, :]
        # parallel_idx = actions[3, :]
        # print('time:',self.time)
        # print('ope:', opes)
        # print('mas:', mas)
        self.N += 1
        # print('N:', self.N)


        # Update schedulable mask
        # self.update_masks_after_selection(opes)
        self.selected_mask[self.batch_idxes, opes] = True
        # Removed unselected O-M arcs of the scheduled operations
        remain_ope_ma_adj = torch.zeros(size=(self.batch_size, self.num_mas), dtype=torch.int64)
        remain_ope_ma_adj[self.batch_idxes, mas] = 1
        self.ope_ma_adj_batch[self.batch_idxes, opes] = remain_ope_ma_adj[self.batch_idxes, :]
        self.proc_times_batch *= self.ope_ma_adj_batch

        # Update for some O-M arcs are removed, such as 'Status', 'Number of neighboring machines' and 'Processing time'
        proc_times = self.proc_times_batch[self.batch_idxes, opes, mas]
        # print('proc time:', proc_times)
        # print('comp time:', self.time + proc_times)
        self.feat_opes_batch[self.batch_idxes, :3, opes] = torch.stack((torch.ones(self.batch_idxes.size(0), dtype=torch.float),
                                                                        torch.ones(self.batch_idxes.size(0), dtype=torch.float),
                                                                        proc_times), dim=1)

        self.feat_opes_batch[self.batch_idxes, 2, opes] = proc_times
        # Update 'Number of unscheduled operations in the job'
        start_ope = self.num_ope_biases_batch[self.batch_idxes, jobs]
        end_ope = self.end_ope_max_batch[self.batch_idxes, jobs]
        for i in range(self.batch_idxes.size(0)):
            self.feat_opes_batch[self.batch_idxes[i], 3, start_ope[i]:end_ope[i]+1] -= 1

        # Update 'Start time' and 'Job completion time'
        self.feat_opes_batch[self.batch_idxes, 5, opes] = self.time[self.batch_idxes]

        mask_updated = torch.zeros((self.batch_size, self.num_opes), dtype=torch.bool, device="cuda")
        mask_updated[self.batch_idxes, opes] = True
        self.feat_opes_batch[self.batch_idxes, 5, :]=self.batch_dynamic_update(self.feat_opes_batch[self.batch_idxes, 5, :], self.feat_opes_batch[self.batch_idxes, 2, :], self.ope_sub_adj_batch[self.batch_idxes, :, :], self.ope_pre_adj_batch[self.batch_idxes, :, :], mask_updated[self.batch_idxes, :])
        # self.feat_opes_batch[self.batch_idxes, 5, :]=self.update_earliest_start_times(opes, self.feat_opes_batch[self.batch_idxes, 5, :], self.feat_opes_batch[self.batch_idxes, 2, :])
        # # end_time_batch = (self.feat_opes_batch[self.batch_idxes, 5, :] +
        # #                   self.feat_opes_batch[self.batch_idxes, 2, :]).gather(1, self.end_ope_biases_batch[self.batch_idxes, :])
        end_time_batch = self.get_job_max_end_times(self.feat_opes_batch[self.batch_idxes, :, :], self.end_ope_biases_batch[self.batch_idxes, :])




        self.feat_opes_batch[self.batch_idxes, 4, :] = convert_feat_job_2_ope(end_time_batch, self.opes_appertain_batch[self.batch_idxes,:])

        # Update partial schedule (state)
        self.schedules_batch[self.batch_idxes, opes, :2] = torch.stack((torch.ones(self.batch_idxes.size(0)), mas), dim=1)
        self.schedules_batch[self.batch_idxes, :, 2] = self.feat_opes_batch[self.batch_idxes, 5, :]
        self.schedules_batch[self.batch_idxes, :, 3] = self.feat_opes_batch[self.batch_idxes, 5, :] + \
                                                       self.feat_opes_batch[self.batch_idxes, 2, :]
        self.machines_batch[self.batch_idxes, mas, 0] = torch.zeros(self.batch_idxes.size(0))
        self.machines_batch[self.batch_idxes, mas, 1] = self.time[self.batch_idxes] + proc_times
        # print('proc_times', proc_times)
        self.machines_batch[self.batch_idxes, mas, 2] += proc_times
        self.machines_batch[self.batch_idxes, mas, 3] = opes.float()

        # Update feature vectors of machines
        self.feat_mas_batch[self.batch_idxes, 0, :] = torch.count_nonzero(self.ope_ma_adj_batch[self.batch_idxes, :, :], dim=1).float()
        self.feat_mas_batch[self.batch_idxes, 1, mas] = self.time[self.batch_idxes] + proc_times
        utiliz = self.machines_batch[self.batch_idxes, :, 2]
        cur_time = self.time[self.batch_idxes, None].expand_as(utiliz)
        utiliz = torch.minimum(utiliz, cur_time)
        utiliz = utiliz.div(self.time[self.batch_idxes, None] + 1e-9)
        self.feat_mas_batch[self.batch_idxes, 2, :] = utiliz

        # Update other variable according to actions
        B = self.batch_idxes.size(0)
        K = self.max_parallel_opes
        # Construct indices
        batch_indices = self.batch_idxes                      # shape: [B]
        job_indices = jobs                                     # shape: [B]
        # Extract corresponding ope_step_batch, get shape [B, K]
        step_slice = self.ope_step_batch[batch_indices, job_indices, :]  # shape: [B, K]
        # Expand opes for comparison
        ope_values = opes.unsqueeze(1).expand(-1, K)           # shape: [B, K]
        # Matching
        match_mask = (step_slice == ope_values)                # shape: [B, K]
        # Update
        self.mask_job_procing_batch[batch_indices, job_indices, :] |= match_mask

        # Update ope_step_batch
        self._update_available_operations(self.batch_idxes, opes, jobs)
        # print('ope_step_batch', self.ope_step_batch)
        # Update mask_repetition
        self.mask_repetition = self.mark_first_occurrences_batch(self.ope_step_batch)
        # Remove duplicate actions
        self.mask_job_procing_batch = self.mask_job_procing_batch | (~self.mask_repetition)
        self.mask_ma_procing_batch[self.batch_idxes, mas] = True
        self.mask_job_finish_batch = torch.where(self.ope_step_batch==self.end_ope_biases_batch,
                                                 True, self.mask_job_finish_batch)
        self.done_batch = (self.N >= self.nums_opes)
        # print('done_batch', self.done_batch)

        self.done = self.done_batch.all()

        # Calculate reward
        max_1 = torch.max(self.feat_opes_batch[:, 4, :], dim=1)[0]
        self.reward_batch = self.makespan_batch - max_1
        self.makespan_batch = max_1


        # Check if there are still O-M pairs to be processed, otherwise the environment transits to the next time
        
        flag_trans_2_next_time = self.if_no_eligible()
        while ~((~((flag_trans_2_next_time==0) & (~self.done_batch))).all()):
            self.next_time(flag_trans_2_next_time)
            flag_trans_2_next_time = self.if_no_eligible()
            

        # Update the vector for uncompleted instances
        mask_finish = (self.N+1) <= self.nums_opes
        if ~(mask_finish.all()):
            self.batch_idxes = torch.arange(self.batch_size)[mask_finish]
        # print('batch_idxes', self.batch_idxes)
        # Update state of the environment
        self.state.update(self.batch_idxes, self.feat_opes_batch, self.feat_mas_batch, self.proc_times_batch,
            self.ope_ma_adj_batch, self.mask_job_procing_batch, self.mask_job_finish_batch, self.mask_ma_procing_batch,
                          self.ope_step_batch, self.time)
        # print('updated_time:',self.time)
        # print('mask_job_procing_batch:',self.mask_job_procing_batch)
        # print('mask_ma_procing_batch:',self.mask_ma_procing_batch)

        return self.state, self.reward_batch, self.done_batch

    def next_time(self, flag_trans_2_next_time):
            '''
            Transit to the next time
            '''
            # need to transit
            flag_need_trans = (flag_trans_2_next_time==0) & (~self.done_batch)
            # available_time of machines
            a = self.machines_batch[:, :, 1]
            # print('Earliest available time of machines\n', a)
            # print('time', self.time)
            # remain available_time greater than current time
            b = torch.where(a > self.time[:, None], a, torch.max(self.feat_opes_batch[:, 4, :]) + 1000.0)
            # print('b', b)
            # Return the minimum value of available_time (the time to transit to)
            c = torch.min(b, dim=1)[0]
            # Detect the machines that completed (at above time)
            d = torch.where((a == c[:, None]) & (self.machines_batch[:, :, 0] == 0) & flag_need_trans[:, None], True, False)
            # The time for each batch to transit to or stay in
            e = torch.where(flag_need_trans, c, self.time)
            self.time = e
            # print('time', self.time)
            f = torch.where(d, self.machines_batch[:, :, 3].double(), -1.0).float()

            # Get batch dimension index (batch_size, num_mas)
            batch_idx = torch.arange(self.batch_size).unsqueeze(1).expand_as(f)

            # Filter out -1, keep only valid operation numbers
            valid_mask = f >= 0  # Generate boolean mask (batch_size, num_mas)
            valid_f = f[valid_mask].long()  # Keep only operation numbers >= 0 and convert to long
            valid_batch_idx = batch_idx[valid_mask]  # Keep only corresponding batch indices

            # Mark completed operations
            self.finished_opes[valid_batch_idx, valid_f] = True  # Or 1

            # Update partial schedule (state), variables and feature vectors
            aa = self.machines_batch.transpose(1, 2)
            aa[d, 0] = 1
            self.machines_batch = aa.transpose(1, 2)

            utiliz = self.machines_batch[:, :, 2]
            cur_time = self.time[:, None].expand_as(utiliz)
            utiliz = torch.minimum(utiliz, cur_time)
            utiliz = utiliz.div(self.time[:, None] + 1e-5)
            self.feat_mas_batch[:, 2, :] = utiliz

            # self.update_schedulable_mask()
            self.update_masks_vectorized()
            self.mask_ma_procing_batch[d] = False
            # print('machine', self.mask_ma_procing_batch)
            self.mask_job_finish_batch = torch.where(self.ope_step_batch == self.end_ope_biases_batch,
                                                    True, self.mask_job_finish_batch)
            
    def update_masks_vectorized(self):
        # Pre-calculate schedulable status of all nodes (batch_size, num_nodes)
        # Check if all predecessors of each operation are completed
        pre_cond = ~(self.ope_pre_adj_batch & ~self.finished_opes[:, None, :]).any(axis=2)
        schedulable_mask = pre_cond
        
        # Joint condition check (using broadcasting)
        flat_ope_step = self.ope_step_batch.view(self.batch_size, -1)
        cond_mask = (
            schedulable_mask.gather(1, flat_ope_step)  # Schedulability
            & ~self.selected_mask.gather(1, flat_ope_step)  # Not selected
        ).view_as(self.mask_job_procing_batch)
        
        # Batch update mask
        self.mask_job_procing_batch[cond_mask] = False



    def if_no_eligible(self):
        '''
        Check if there are still schedulable operations
        '''
        ope_step_batch = self.ope_step_batch
        op_proc_time = self.proc_times_batch.gather(1, ope_step_batch.flatten(1).unsqueeze(-1).expand(-1, -1,
                                                                                        self.proc_times_batch.size(2)))
        ma_eligible = ~self.mask_ma_procing_batch.unsqueeze(1).expand_as(op_proc_time)
        # print(ma_eligible)
        job_eligible = ~(self.mask_job_procing_batch.flatten(1))[:, :, None].expand_as(
            op_proc_time)
        # print('job_eligible\n', job_eligible)
        flag_trans_2_next_time = torch.sum(torch.where(ma_eligible & job_eligible, op_proc_time.double(), 0.0).transpose(1, 2),
                                           dim=[1, 2])

        return flag_trans_2_next_time

    def reset(self):
        '''
        Reset the environment to its initial state
        '''
        self.proc_times_batch = copy.deepcopy(self.old_proc_times_batch)
        self.ope_ma_adj_batch = copy.deepcopy(self.old_ope_ma_adj_batch)
        # self.cal_cumul_adj_batch = copy.deepcopy(self.old_cal_cumul_adj_batch)
        self.feat_opes_batch = copy.deepcopy(self.old_feat_opes_batch)
        self.feat_mas_batch = copy.deepcopy(self.old_feat_mas_batch)
        self.state = copy.deepcopy(self.old_state)
        self.mask_repetition = copy.deepcopy(self.old_mask_repetition)

        self.batch_idxes = torch.arange(self.batch_size)
        self.time = torch.zeros(self.batch_size)
        self.N = torch.zeros(self.batch_size)
        self.ope_step_batch = copy.deepcopy(self.old_ope_step_batch)
        self.mask_job_procing_batch = torch.full(size=(self.batch_size, self.num_jobs, self.max_parallel_opes), dtype=torch.bool, fill_value=False)
        self.mask_job_finish_batch = torch.full(size=(self.batch_size, self.num_jobs, self.max_parallel_opes), dtype=torch.bool, fill_value=False)
        self.mask_ma_procing_batch = torch.full(size=(self.batch_size, self.num_mas), dtype=torch.bool, fill_value=False)
        self.schedules_batch = torch.zeros(size=(self.batch_size, self.num_opes, 4))
        self.schedules_batch[:, :, 2] = self.feat_opes_batch[:, 5, :]
        self.schedules_batch[:, :, 3] = self.feat_opes_batch[:, 5, :] + self.feat_opes_batch[:, 2, :]
        self.machines_batch = torch.zeros(size=(self.batch_size, self.num_mas, 4))
        self.machines_batch[:, :, 0] = torch.ones(size=(self.batch_size, self.num_mas))

        self.makespan_batch = torch.max(self.feat_opes_batch[:, 4, :], dim=1)[0]
        self.done_batch = self.mask_job_finish_batch.all(dim=(1, 2))
        self.finished_opes = torch.full(size=(self.batch_size, self.num_opes), dtype=torch.bool, fill_value=False)
        # self.finished_opes = [[] for _ in range(self.batch_size)]


        """Reset all dynamic states (for new episode)"""
        # self.remaining_degree.copy_(self.in_degree)  # Restore initial in-degree
        self.selected_mask.fill_(False)              # Clear selected markers
        # self.schedulable_mask = (self.remaining_degree == 0) & ~self.selected_mask
        return self.state

    def render(self, mode='human'):
        '''
        Deprecated in the final experiment
        '''
        if self.show_mode == 'draw':
            num_jobs = self.num_jobs
            num_mas = self.num_mas
            print(sys.argv[0])
            color = read_json("./utils/color_config")["gantt_color"]
            if len(color) < num_jobs:
                num_append_color = num_jobs - len(color)
                color += ['#' + ''.join([random.choice("0123456789ABCDEF") for _ in range(6)]) for c in
                          range(num_append_color)]
            write_json({"gantt_color": color}, "./utils/color_config")
            for batch_id in range(self.batch_size):
                schedules = self.schedules_batch[batch_id].to('cpu')
                fig = plt.figure(figsize=(10, 6))
                fig.canvas.set_window_title('Visual_gantt')
                axes = fig.add_axes([0.1, 0.1, 0.72, 0.8])
                y_ticks = []
                y_ticks_loc = []
                for i in range(num_mas):
                    y_ticks.append('Machine {0}'.format(i))
                    y_ticks_loc.insert(0, i + 1)
                labels = [''] * num_jobs
                for j in range(num_jobs):
                    labels[j] = "job {0}".format(j + 1)
                patches = [mpatches.Patch(color=color[k], label="{:s}".format(labels[k])) for k in range(self.num_jobs)]
                axes.cla()
                axes.set_title(u'FJSP Schedule')
                axes.grid(linestyle='-.', color='gray', alpha=0.2)
                axes.set_xlabel('Time')
                axes.set_ylabel('Machine')
                axes.set_yticks(y_ticks_loc, y_ticks)
                axes.legend(handles=patches, loc=2, bbox_to_anchor=(1.01, 1.0), fontsize=int(14 / pow(1, 0.3)))
                axes.set_ybound(1 - 1 / num_mas, num_mas + 1 / num_mas)
                for i in range(int(self.nums_opes[batch_id])):
                    id_ope = i
                    idx_job, idx_ope = self.get_idx(id_ope, batch_id)
                    id_machine = schedules[id_ope][1]
                    axes.barh(id_machine,
                             0.2,
                             left=schedules[id_ope][2],
                             color='#b2b2b2',
                             height=0.5)
                    axes.barh(id_machine,
                             schedules[id_ope][3] - schedules[id_ope][2] - 0.2,
                             left=schedules[id_ope][2]+0.2,
                             color=color[idx_job],
                             height=0.5)
                plt.show()
        return

    def get_idx(self, id_ope, batch_id):
        '''
        Get job and operation (relative) index based on instance index and operation (absolute) index
        '''
        idx_job = max([idx for (idx, val) in enumerate(self.num_ope_biases_batch[batch_id]) if id_ope >= val])
        idx_ope = id_ope - self.num_ope_biases_batch[batch_id][idx_job]
        return idx_job, idx_ope

    def validate_gantt(self):
        '''
        Verify whether the schedule is feasible
        '''
        ma_gantt_batch = [[[] for _ in range(self.num_mas)] for __ in range(self.batch_size)]
        for batch_id, schedules in enumerate(self.schedules_batch):
            for i in range(int(self.nums_opes[batch_id])):
                step = schedules[i]
                ma_gantt_batch[batch_id][int(step[1])].append([i, step[2].item(), step[3].item()])
        proc_time_batch = self.proc_times_batch

        # Check whether there are overlaps and correct processing times on the machine
        flag_proc_time = 0
        flag_ma_overlap = 0
        flag = 0
        for k in range(self.batch_size):
            ma_gantt = ma_gantt_batch[k]
            proc_time = proc_time_batch[k]
            for i in range(self.num_mas):
                ma_gantt[i].sort(key=lambda s: s[1])
                for j in range(len(ma_gantt[i])):
                    if (len(ma_gantt[i]) <= 1) or (j == len(ma_gantt[i])-1):
                        break
                    if ma_gantt[i][j][2]>ma_gantt[i][j+1][1]:
                        flag_ma_overlap += 1
                    if ma_gantt[i][j][2]-ma_gantt[i][j][1] != proc_time[ma_gantt[i][j][0]][i]:
                        flag_proc_time += 1
                    flag += 1

        # Check job order and overlap
        flag_ope_overlap = 0
        for k in range(self.batch_size):
            schedule = self.schedules_batch[k]
            nums_ope = self.nums_ope_batch[k]
            num_ope_biases = self.num_ope_biases_batch[k]
            for i in range(self.num_jobs):
                if int(nums_ope[i]) <= 1:
                    continue
                for j in range(int(nums_ope[i]) - 1):
                    step = schedule[num_ope_biases[i]+j]
                    next = torch.where(self.ope_sub_adj_batch[k, num_ope_biases[i]+j]==1)[0].tolist()
                    for n in next:
                        if n != -1:
                            step_next = schedule[n]
                            if step[3] > step_next[2]:
                                print(num_ope_biases[i]+j)
                                flag_ope_overlap += 1

        # Check whether there are unscheduled operations
        flag_unscheduled = 0
        for batch_id, schedules in enumerate(self.schedules_batch):
            count = 0
            for i in range(schedules.size(0)):
                if schedules[i][0]==1:
                    count += 1
            add = 0 if (count == self.nums_opes[batch_id]) else 1
            flag_unscheduled += add
        # print(flag_ma_overlap, flag_ope_overlap, flag_proc_time, flag_unscheduled)
        if flag_ma_overlap + flag_ope_overlap + flag_proc_time + flag_unscheduled != 0:
            return False, self.schedules_batch
        else:
            return True, self.schedules_batch

    def close(self):
        pass

    def _update_available_operations(self, batch_idxes, opes, jobs):
        """Update processable operations for each job"""
        # print('batch_idxes', batch_idxes)
        for batch_idx, job_idx, ope_x in zip(batch_idxes, jobs, opes):
            # job_idx = jobs[batch_idx]
            # ope_x = opes[batch_idx]
            ope_idx = torch.where(self.ope_step_batch[batch_idx, job_idx, :] == ope_x)[0].tolist()
            sub_list = torch.where(self.ope_sub_adj_batch[batch_idx, ope_x, :] == 1)[0].tolist()
            # print('sub_list:',sub_list)

            if len(sub_list) == 1:
                for id in ope_idx:
                        self.ope_step_batch[batch_idx, job_idx, id] = sub_list[0]
                # self.ope_step_batch[batch_idx, job_idx, 0] = sub_list[0]
            elif len(sub_list) > 1:
                new_ope = torch.tensor(sub_list, device=self.device)
                for i in range(len(new_ope)):
                        self.ope_step_batch[batch_idx, job_idx, i] = new_ope[i]
            else:
                pass

    

    def compute_earliest_start_times(self, duration):
        """
        Calculate the earliest start time (EST) for each operation in batch data
        """
        batch_size, num_opes, _ = self.ope_pre_adj_batch.shape

        # Initialize earliest start times, all operations set to -inf
        EST = torch.full((batch_size, num_opes), float('-inf'), device=self.device)

        # Calculate source nodes (operations without predecessors), their EST is set to 0
        no_predecessors = ~self.ope_pre_adj_batch.any(dim=-1)  # (batch_size, num_opes)
        EST[no_predecessors] = 0  # EST for operations without predecessors is set to 0

        # Iteratively update EST (topological sort propagation)
        for _ in range(num_opes):  # DAG needs at most num_opes updates
            # Calculate earliest finish time (EFT) of predecessor operations
            EFT = EST.unsqueeze(1) + duration.unsqueeze(1)  # (batch_size, 1, num_opes)

            # Keep only EFT of valid predecessors
            valid_EFT = torch.where(self.ope_pre_adj_batch, EFT, torch.full_like(EFT, float('-inf')))

            # Update current operation's EST
            EST = torch.maximum(EST, valid_EFT.max(dim=-1).values)

        return EST  # (batch_size, num_opes)




    def get_job_max_end_times(self, feat_opes_batch, end_ope_biases_batch):
        """
        Calculate the maximum completion time for each job.
        Params:
            feat_opes_batch: Operation features [batch_size, num_features, num_operations]
            end_ope_biases_batch: End operation index for each job [batch_size, num_jobs, max_end_ops]
        Returns:
            max_end_times: Maximum completion time for each job [batch_size, num_jobs]
        """
        # Calculate completion times for all operations
        end_times_all = feat_opes_batch[:, 5, :] + feat_opes_batch[:, 2, :]
        
        # Collect end operation times for each job
        batch_size, num_jobs, max_end_ops = end_ope_biases_batch.shape
        end_times_per_job = end_times_all.gather(
            1, 
            end_ope_biases_batch.view(batch_size, -1)
        ).view(batch_size, num_jobs, max_end_ops)
        
        # Take the maximum completion time for each job
        max_end_times = end_times_per_job.max(dim=2)[0]
        
        return max_end_times


    def mark_first_occurrences_batch(self, tensor):
        """
        Input tensor shape: (batch_size, H, W)
        Output mask shape: (batch_size, H, W), True indicates non-repeating or first occurrence of a repeating element
        """
        batch_size, H, W = tensor.shape
        
        # 1. Adjust tensor values to ensure uniqueness across batches
        max_val = tensor.max().item()
        M = max_val + 1
        batch_indices = torch.arange(batch_size, device=tensor.device).view(-1, 1, 1)
        adjusted_tensor = tensor + batch_indices * M
        
        # 2. Flatten and process the entire tensor
        flat_adjusted = adjusted_tensor.view(-1)
        unique_values, inverse_indices, counts = torch.unique(
            flat_adjusted, return_inverse=True, return_counts=True
        )
        
        # 3. Mark duplicate elements
        is_duplicate = torch.isin(flat_adjusted, unique_values[counts > 1])
        
        # 4. Find the first occurrence position for each element (compatible with older versions)
        sorted_indices = torch.argsort(flat_adjusted)
        sorted_values = flat_adjusted[sorted_indices]
        unique_mask = torch.cat([torch.tensor([True], device=tensor.device), 
                                sorted_values[1:] != sorted_values[:-1]])
        first_occurrence_indices = sorted_indices[unique_mask]
        
        # 5. Generate first occurrence mask
        mask_first_occurrence = torch.zeros_like(flat_adjusted, dtype=torch.bool)
        mask_first_occurrence[first_occurrence_indices] = True
        
        # 6. Generate final mask
        mask_flat = ~is_duplicate | mask_first_occurrence
        mask = mask_flat.view(batch_size, H, W)
        
        return mask

    def update_earliest_start_times(self, selected_nodes, EST, proc_times):
        """
        Update Earliest Start Times (EST) for all affected operations

        :param selected_nodes: shape (B_orig,), Index of currently scheduled operations. May contain invalid indices for completed batches.
        :param EST: shape (B_orig, num_opes), Earliest Start Time for each operation. Modified in-place.
        :param proc_times: shape (B_orig, num_opes), Processing time for each operation on current machine
        """
        B_orig, O = EST.shape  # B_orig is original batch size, O is number of operations
        device = self.device

        # 1. Identify active batches: batches with valid indices in selected_nodes
        active_batch_mask = (selected_nodes >= 0) & (selected_nodes < O)
        active_b_indices_orig = torch.where(active_batch_mask)[0]

        if active_b_indices_orig.numel() == 0:
            return # No active batches, no action needed

        # 2. Filter data for active batches
        s_nodes_active = selected_nodes[active_b_indices_orig] # (B_active,)
        # Operate on active part of original EST, or clone it
        # To avoid ambiguity and ensure changes to EST reflect back to caller,
        # we operate on a subset of EST or write back EST_active at the end.
        EST_active = EST[active_b_indices_orig].clone() # (B_active, O)
        proc_times_active = proc_times[active_b_indices_orig] # (B_active, O)
        
        # Get adjacency matrix for active batches: adj[b_active, from_op, to_op]
        # Shape of ope_sub_adj_batch_active: (B_active, O, O)
        ope_sub_adj_batch_active = self.ope_sub_adj_batch[active_b_indices_orig]

        B_active = active_b_indices_orig.numel()
        active_subset_batch_idx = torch.arange(B_active, device=device) # (B_active,)

        # Initialize update_mask_active: mark direct successors of s_nodes_active
        # These are the first batch of nodes potentially affected by s_nodes_active scheduling
        update_mask_active = torch.zeros(size=(B_active, O), dtype=torch.bool, device=device)
        
        # initial_successors_mask[b, op_idx] is True if op_idx is a successor of s_nodes_active[b]
        # ope_sub_adj_batch_active[batch_idx, predecessor_idx, successor_idx]
        # So, to get successors of s_nodes_active[b], we need ope_sub_adj_batch_active[b, s_nodes_active[b], :]
        initial_successors_mask = ope_sub_adj_batch_active[active_subset_batch_idx, s_nodes_active, :]
        
        # Mark these initial successors in update_mask_active
        # (Ensure initial_successors_mask is boolean)
        update_mask_active[initial_successors_mask] = True
        
        # ESTs of s_nodes_active are considered fixed by their scheduling.
        # Their completion times (EFTs) will propagate.
        # The EST_active for s_nodes_active should already be their actual start time.
        # No EST update is needed for s_nodes_active themselves *within this propagation loop*.
        # We mark their successors to start the propagation.
        # Ensure s_nodes_active themselves are not in the update_mask_active initially from this step
        update_mask_active[active_subset_batch_idx, s_nodes_active] = False


        while update_mask_active.any():
            # affected_b_active, affected_o_active are indices relative to active subset (shape: num_affected)
            # These are the operations to check/update EST in this iteration (call them 'j')
            affected_b_active, affected_o_active = torch.where(update_mask_active)

            # Record current EST for these operations to check for changes later
            old_est_for_affected = EST_active[affected_b_active, affected_o_active].clone()

            # --- Core Modification: Calculate new EST for affected operations ---
            # EST_j = max_{p is predecessor of j} (EST_p + proc_time_p)
            
            # 1. Calculate current EFT for all operations: EFT_p = EST_p + proc_time_p
            all_ops_eft_active = EST_active + proc_times_active  # Shape: (B_active, O)

            # 2. For each operation j, find the maximum EFT_p among all its predecessors p
            # adj[b, p, j] = True means p is a predecessor of j
            # We need ope_sub_adj_batch_active, shape (B_active, O_pred, O_succ)
            
            # Expand all_ops_eft_active to match adjacency matrix dimensions for broadcasting
            # expanded_efts[b, p, s] will be EFT_p (if p is a predecessor of s)
            expanded_efts = all_ops_eft_active.unsqueeze(2).expand(-1, -1, O) # (B_active, O_pred, O_succ)
            
            # Mask using adjacency matrix, keeping only EFT of real predecessors
            # Use a very small value (e.g., -inf) for non-predecessors so they don't affect max operation
            # Note: ope_sub_adj_batch_active[b, p, s] means p->s
            masked_pred_efts = torch.where(
                ope_sub_adj_batch_active, # (B_active, O_pred, O_succ)
                expanded_efts,            # (B_active, O_pred, O_succ)
                torch.tensor(-float('inf'), device=device, dtype=all_ops_eft_active.dtype)
            )
            
            # For each operation s (O_succ dimension), calculate max EFT of all its predecessors p (O_pred dimension)
            max_incoming_eft_for_all_ops = torch.max(masked_pred_efts, dim=1).values # (B_active, O_succ)
            
            # EST cannot be negative, replace -inf with 0 (assuming EST>=0 and operations without predecessors have EST=0)
            max_incoming_eft_for_all_ops = torch.clamp(max_incoming_eft_for_all_ops, min=0.0)

            # Get newly calculated EST values for currently affected operations (affected_o_active)
            calculated_est_from_preds = max_incoming_eft_for_all_ops[affected_b_active, affected_o_active]
            
            # --- Core Modification End ---

            # Compare newly calculated EST with old EST to see if there are changes
            # EST should be non-decreasing and at least the value calculated from predecessors
            # new_est_active = torch.maximum(old_est_for_affected, calculated_est_from_preds)
            # Standard approach: update if calculated_est_from_preds > old_est_for_affected
            # Since EST_active updates during iterations, representing currently known earliest start time.

            new_est_for_affected = calculated_est_from_preds # EST is determined by its predecessors

            changed_mask_within_affected = new_est_for_affected > old_est_for_affected
            
            changed_b_active = affected_b_active[changed_mask_within_affected]
            changed_o_active = affected_o_active[changed_mask_within_affected]

            if changed_b_active.numel() == 0:
                break  # If no EST changes, propagation is complete, break loop

            # Update EST for operations that changed
            EST_active[changed_b_active, changed_o_active] = new_est_for_affected[changed_mask_within_affected]

            # Reset mask for next propagation round and mark successors of newly changed operations
            update_mask_active.zero_()
            if changed_b_active.numel() > 0:
                # successors_of_changed_ops[i, succ_idx] is True if succ_idx is a successor of changed_o_active[i]
                # in batch changed_b_active[i]
                successors_of_changed_ops = ope_sub_adj_batch_active[changed_b_active, changed_o_active, :] # Shape: (num_changed, O)
                
                # Use advanced indexing and OR operation to update update_mask_active
                # update_mask_active[changed_b_active, :] |= successors_of_changed_ops
                # Standard way: iterate to set, or build a sparse tensor, |= works for booleans.
                # To be safe, iterate:
                for i in range(changed_b_active.shape[0]):
                    b_idx = changed_b_active[i]
                    # o_idx = changed_o_active[i] # o_idx not needed for entire row successors
                    update_mask_active[b_idx] |= successors_of_changed_ops[i]
                
                # Ensure processed nodes don't re-enter mask unless predecessors change again.
                # (But if EST updated, its successors need checking, which is correct)
                # Also ensure selected_nodes themselves are not incorrectly added to update_mask
                update_mask_active[active_subset_batch_idx, s_nodes_active] = False


        # 3. Update original EST tensor using results from active subset
        EST[active_b_indices_orig, :] = EST_active
        return EST
    
    def batch_dynamic_update(self, est, pro_time, adj_successors, adj_predecessors, mask_updated):
        ct = est + pro_time
        while mask_updated.any():
            # Calculate affected successor nodes
            successors = torch.matmul(
                mask_updated.float().unsqueeze(1),  # (B,1,N)
                adj_successors.float()              # (B,N,N)
            ).squeeze(1)                            # (B,N)
            successors = successors > 0
            
            # Calculate max(ct[predecessors]) for all nodes
            max_ct = torch.max(
                adj_predecessors.float() * ct.unsqueeze(1),
                dim=2
            ).values # (B, N)
            
            # Determine nodes that need updating
            update_mask = successors & (max_ct != est)
            est[update_mask] = max_ct[update_mask]
            ct[update_mask] = est[update_mask] + pro_time[update_mask]
            
            # Prepare for next iteration
            mask_updated = update_mask
        return est