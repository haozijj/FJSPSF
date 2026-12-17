import torch
from collections import deque

def nums_detec(lines):
    '''检测实例的规模信息'''
    # 预处理输入行
    if isinstance(lines[0], str):
        lines = [line.strip() for line in lines if not line.startswith('#')]
    else:
        lines = [line.strip() for sublist in lines for line in sublist if not line.startswith('#')]

    # 读取第一行：总操作数N，优先关系边数A，机器数K
    N, A, K = map(int, lines[0].split())

    # 构建邻接表和反向邻接表
    adj = [[] for _ in range(N)]
    rev_adj = [[] for _ in range(N)]
    in_degree = [0] * N
    out_degree = [0] * N

    for i in range(1, A + 1):
        pre, succ = map(int, lines[i].split())
        adj[pre].append(succ)
        rev_adj[succ].append(pre)
        out_degree[pre] += 1
        in_degree[succ] += 1

    # 连通分量统计工件数量
    visited = [False] * N
    num_jobs = 0

    for op in range(N):
        if not visited[op]:
            queue = deque([op])
            visited[op] = True
            while queue:
                cur = queue.popleft()
                for neighbor in adj[cur] + rev_adj[cur]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)
            num_jobs += 1

    # 最大并行工序数
    max_parallel_ope = max(max(in_degree), max(out_degree)) if N > 0 else 1

    return num_jobs, K, N, max_parallel_ope


def load_fjs(lines, num_machines, num_operations, max_parallel_ope):
    '''加载FJSP实例数据'''
    if isinstance(lines[0], str):
        lines = [line.strip() for line in lines if not line.startswith('#')]
    else:
        lines = [line.strip() for sublist in lines for line in sublist if not line.startswith('#')]

    N, A, K = map(int, lines[0].split())

    matrix_proc_time = torch.zeros((num_operations, num_machines))
    matrix_ope_ma = torch.zeros((num_operations, num_machines))
    matrix_pre_proc = torch.zeros((num_operations, num_operations), dtype=torch.bool)
    matrix_sub_proc = torch.zeros((num_operations, num_operations), dtype=torch.bool)

    adj = [[] for _ in range(N)]
    rev_adj = [[] for _ in range(N)]

    for i in range(1, A + 1):
        pre, succ = map(int, lines[i].split())
        matrix_pre_proc[succ, pre] = True
        matrix_sub_proc[pre, succ] = True
        adj[pre].append(succ)
        rev_adj[succ].append(pre)

    for i in range(N):
        line_data = list(map(int, lines[i + A + 1].split()))
        num_available_machines = line_data[0]
        for j in range(num_available_machines):
            m_id = line_data[2 * j + 1]
            time = line_data[2 * j + 2]
            matrix_proc_time[i, m_id] = time
            matrix_ope_ma[i, m_id] = 1

    visited = [False] * N
    job_ops_list = []

    for op in range(N):
        if not visited[op]:
            queue = deque([op])
            visited[op] = True
            job_ops = []

            while queue:
                curr = queue.popleft()
                job_ops.append(curr)
                for neighbor in adj[curr] + rev_adj[curr]:
                    if not visited[neighbor]:
                        visited[neighbor] = True
                        queue.append(neighbor)

            job_ops_list.append(job_ops)

    num_jobs = len(job_ops_list)
    opes_appertain = torch.zeros(num_operations, dtype=torch.long)
    num_ope_biases = torch.zeros(num_jobs, dtype=torch.long)
    nums_ope = torch.zeros(num_jobs, dtype=torch.long)
    job_first_ops = [[] for _ in range(num_jobs)]
    job_last_ops = [[] for _ in range(num_jobs)]
    final_ope_max = torch.zeros(num_jobs, dtype=torch.long)

    for job_id, job_ops in enumerate(job_ops_list):
        job_set = set(job_ops)
        for op in job_ops:
            opes_appertain[op] = job_id

        for op in job_ops:
            preds = torch.nonzero(matrix_pre_proc[op]).squeeze(-1).tolist()
            if not any(p in job_set for p in preds):
                job_first_ops[job_id].append(op)

            succs = torch.nonzero(matrix_sub_proc[op]).squeeze(-1).tolist()
            if not any(s in job_set for s in succs):
                job_last_ops[job_id].append(op)

        if job_first_ops[job_id]:
            num_ope_biases[job_id] = min(job_first_ops[job_id])
        if job_last_ops[job_id]:
            final_ope_max[job_id] = max(job_last_ops[job_id])
        nums_ope[job_id] = len(job_ops)

    initial_ope = torch.full((num_jobs, max_parallel_ope), -1, dtype=torch.long)
    final_ope = torch.full((num_jobs, max_parallel_ope), -1, dtype=torch.long)
    

    for job_id, starts in enumerate(job_first_ops):
        if starts:
            min_start = min(starts)
            for col, op in enumerate(starts):
                if col < max_parallel_ope:
                    initial_ope[job_id, col] = op
            for col in range(len(starts), max_parallel_ope):
                initial_ope[job_id, col] = min_start

    for job_id, ends in enumerate(job_last_ops):
        if ends:
            proc_times = matrix_proc_time[ends]  # [n_end_ops, n_machines]
            valid = proc_times > 0
            masked = torch.where(valid, proc_times, torch.full_like(proc_times, float('inf')))
            min_proc_per_op = masked.min(dim=1).values
            # final_ope_max[job_id] = min_proc_per_op.max().long()

            min_end = min(ends)
            for col, op in enumerate(ends):
                if col < max_parallel_ope:
                    final_ope[job_id, col] = op
            for col in range(len(ends), max_parallel_ope):
                final_ope[job_id, col] = min_end

    return (matrix_proc_time, matrix_ope_ma, matrix_pre_proc, matrix_sub_proc,
            opes_appertain, num_ope_biases, nums_ope, initial_ope, final_ope,
            final_ope_max)
