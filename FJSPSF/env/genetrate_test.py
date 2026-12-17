import random
import json
import math

# 设置随机种子
random.seed(200)

num_ope = 10
def GetRandomDag():
    all_nodes_connected = False
    
    while not all_nodes_connected:
        nodes = 0
        node_counter = 0
        adjacency = []
        rank_list = []

        i = 0
        num_succ = 1 # 只能有一个结点其后续结点数大于1
        numb_of_operations = min_numb_op_per_job
        while nodes < numb_of_operations:
            # New nodes of 'higher' rank than all nodes generated till now
            new_nodes = 0
            if i == 0:
                new_nodes = random.randint(1, numb_start_end)
            elif nodes + max(nodes_per_rank) > numb_of_operations:
                # new_nodes = nodes + max(nodes_per_rank) - numb_of_operations
                new_nodes = 1
            else:
                new_nodes = random.choice(nodes_per_rank)
                if num_succ == 1 and new_nodes > len(rank_list[i - 1]):
                    num_succ -= 1
                elif num_succ == 0 and new_nodes == len(rank_list[i - 1]):
                    pass
                else:
                    new_nodes = 1

            list = []
            for j in range(new_nodes):
                list.append(node_counter)
                node_counter += 1
            rank_list.append(list)

            # Edges from old nodes ('nodes') to new ones ('new_nodes')
            if i > 0:
                selected_nodes = set()  # 使用集合来跟踪已选择的节点
                for j in rank_list[i - 1]:
                    # 随机选择一个节点，确保不重复
                    if new_nodes > 1 and len(rank_list[i - 1]) > 1:
                        while True:
                            one_connection = random.randint(nodes, nodes + new_nodes - 1)
                            if one_connection not in selected_nodes:  # 检查是否已选择
                                break  # 找到一个未被选择的节点，退出循环
                        adjacency.append((j, one_connection))
                        selected_nodes.add(one_connection)  # 将选择的节点添加到集合中
                    elif new_nodes > 1 and len(rank_list[i - 1]) == 1:
                        for k in range(nodes, nodes + new_nodes):
                            adjacency.append((j, k))
                    else:
                        one_connection = random.randint(nodes, nodes + new_nodes - 1)
                    
                        adjacency.append((j, one_connection))
                        selected_nodes.add(one_connection)  # 将选择的节点添加到集合中
            i += 1
            nodes += new_nodes

        all_nodes_connected = True
        for i in range(nodes):
            node_is_connected = False
            for edge in adjacency:
                if i == edge[0] or i == edge[1]:
                    node_is_connected = True

            if not node_is_connected:
                all_nodes_connected = False

    return nodes, adjacency

with open("./config.json", 'r') as load_f:
        load_dict = json.load(load_f)
env_paras = load_dict["env_paras"]
num_jobs = env_paras["num_jobs"]
num_mas = env_paras["num_mas"]
num_furnaces = env_paras["num_furnaces"]

# 在生成每个工序时，增加predecessor属性
for instance_id in range(100):
    multiplier = instance_id + 1
    instance_name = 'test' + str(multiplier)
    lin = multiplier / 100

    # Parameters SOPS
    # total_numb_of_jobs = 1 + math.ceil(lin * 3)
    total_numb_of_jobs = num_jobs
    min_numb_op_per_job = num_ope
    max_numb_op_per_job = 10


    # print(total_numb_of_jobs, min_numb_op_per_job, max_numb_op_per_job, min_numb_of_machines, max_numb_of_machines, min_numb_of_furnaces, max_numb_of_furnaces)

    fixed_operation_chance = 0.01
    release_operation_chance = 0.025

    # Machine parameters
    numb_of_machines = num_mas
    max_numb_unavs = 4

    # Furnace parameters
    numb_of_furnaces = num_furnaces

    print(total_numb_of_jobs, numb_of_machines, min_numb_op_per_job, numb_of_furnaces)

    # Digraph parameters
    nodes_per_rank = [1, 2]       # Number/chance of nodes per rank (min 1, max 4) -> SOPS
    numb_start_end = 1                  # Max number of nodes at starting ranks
    connection_chance = 0.85            # Chance of adding an arc

    resources = []
    jobs = []
    furnaces = []
    instance = {}

    # Create machines (Remove availability)
    for i in range(numb_of_machines):
        resource = {}
        resource['id'] = i + 1
        # Removed setup_size, setup_color, setup_varnish
        resources.append(resource)
    # Create furnaces
    for i in range(numb_of_furnaces):
        furnace = {}
        furnace['id'] = i + 1
        furnace['size'] = (random.randint(10, 20), random.randint(10, 15))
        furnaces.append(furnace)

    current_numb_operations = 0
    job_id_counter = 1
    amount_proc_k = [0 for k in range(numb_of_machines)]
    while len(jobs) < total_numb_of_jobs:
        job = {}
        job['id'] = job_id_counter
        job['rid'] = job_id_counter
        job['priority'] = 0
        job['duedate'] = 0

        # Define job topology and create operations
        topology = []
        nodes, adjacency = GetRandomDag()
        for i in range(nodes):
            current_numb_operations += 1
            operation = {}
            operation['id'] = i + 1
            operation['rid'] = current_numb_operations
            operation['connection'] = 0
            operation['starting'] = -1

            # Size for setup calculation (remove overlap, color, varnish)
            operation['size'] = (random.randint(2, 10), random.randint(3, 10))

            min_p_res = math.ceil(0.3 * numb_of_machines)
            max_p_res = math.ceil(0.7 * numb_of_machines)
            numb_of_processing_resources = random.randint(min_p_res, max_p_res)
            subset = []
            for j in range(1, numb_of_machines + 1):
                subset.append(j)
            shuffled = sorted(subset, key=lambda k: random.random())
            operation['resources'] = [shuffled[j] for j in range(numb_of_processing_resources)]

            # Define processing time for each resource
            p = random.randint(5, 10)
            index = random.randint(0, numb_of_processing_resources - 1)
            time = []
            for j in range(numb_of_processing_resources):
                time.append(0)
            time[index] = p
            for j in range(numb_of_processing_resources):
                if time[j] == 0:
                    time[j] = random.randint(p, min(2 * p, 10))
                    # time[j] = 2
            operation['time'] = time

            for k in range(len(operation['resources'])):
                amount_proc_k[operation['resources'][k] - 1] += operation['time'][k]

            successors = []
            # Define successors
            for edge in adjacency:
                if edge[0] == i:
                    successors.append(edge[1] + 1)
            operation['sucessors'] = successors
            operation['predecessors'] = []  # Initialize predecessor list

            # Fill predecessors for this operation
            for edge in adjacency:
                if edge[1] == i:
                    operation['predecessors'].append(edge[0] + 1)

            if 'starting' not in operation:
                print(operation)
                quit()
            topology.append(operation)

        # 判断是否需要热处理工序
        # if random.random() < 0.6:  # 60% 的概率添加热处理
        #     num_heat_treatment = random.randint(1, min(3, len(topology))) if len(topology) > 0 else 0
        #     if num_heat_treatment > 0:
        #         start_idx = random.randint(0, len(topology) - num_heat_treatment)
        #         hid = random.randint(1, 100)  # 随机生成一个 hid，您可以根据需要选择生成方式
        #         for j in range(start_idx, start_idx + num_heat_treatment):
        #             topology[j]['is_heat_treatment'] = True
        #             topology[j]['hid'] = hid  # 为热处理工序分配相同的 hid

        job['topology'] = topology
        job_id_counter += 1

        jobs.append(job)

    operation_id = 1
    # Remap the id of each operation
    for i in range(len(jobs)):
        map_ids = {}

        # Set new operation id and store old
        for j in range(len(jobs[i]['topology'])):
            map_ids[jobs[i]['topology'][j]['id']] = operation_id
            jobs[i]['topology'][j]['id'] = operation_id
            operation_id += 1

        # Loop successors and update new ids
        for j in range(len(jobs[i]['topology'])):
            for k in range(len(jobs[i]['topology'][j]['sucessors'])):
                old_value = jobs[i]['topology'][j]['sucessors'][k]
                jobs[i]['topology'][j]['sucessors'][k] = map_ids[old_value]
            for k in range(len(jobs[i]['topology'][j]['predecessors'])):
                old_value = jobs[i]['topology'][j]['predecessors'][k]
                jobs[i]['topology'][j]['predecessors'][k] = map_ids[old_value]

    # 0 at index k if there is no fixed at machine k
    fixed_at_k = [0 for k in range(numb_of_machines)]
    numb_of_fixed = 0
    for i in range(len(jobs)):
        if random.random() <= fixed_operation_chance and numb_of_fixed < numb_of_machines:
            random_resource = random.randint(0, numb_of_machines-1)
            while fixed_at_k[random_resource] != 0:
                random_resource = random.randint(0, numb_of_machines-1)

            if fixed_at_k[random_resource] == 0:
                end_availability = 99  # Fixed no availability check, always available
                time = random.randint(1, 99)
                if end_availability - 20 > time:
                    start = random.randint(20, end_availability - time - 1)

                    jobs[i]['topology'][0]['resources'] = [random_resource + 1]
                    jobs[i]['topology'][0]['time'] = [time]
                    jobs[i]['topology'][0]['starting'] = start
                    jobs[i]['topology'][0]['release'] = 0

                    fixed_at_k[random_resource] = 1
            numb_of_fixed += 1

    # 判断是否需要热处理工序
    hid = 0
    for i in jobs:
        for j in i['topology']:
            if len(j['predecessors'])==1:

                for k in i['topology']:
                    if k['id'] == j['predecessors'][0]:
                        if 'is_heat_treatment' in k:  # 检查字典中是否包含 'is_heat_treatment' 键
                            # print('!!!!!!!')
                            j['is_heat_treatment'] = True
                            j['hid'] = k['hid']
                            j['size'] = k['size']
                        elif len(k['sucessors']) > 1:
                            j['is_heat_treatment'] = True
                            j['hid'] = hid
                            hid += 1



    instance['resources'] = resources
    instance['jobs'] = jobs
    instance['furnaces'] = furnaces

    with open('C:/Users/haozi/Desktop/fjsp-drl-hot-v1/data_test/dag/{}_{}/'.format(num_jobs, num_mas) + instance_name + '.json', 'w') as outfile:
        json.dump(instance, outfile, indent=4, sort_keys=False)
