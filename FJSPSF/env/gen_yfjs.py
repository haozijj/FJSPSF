import time
import math
# import random # Not used by the core generator

class DAGGenerator:
  """
  Generates instances for the Flexible Job Shop Problem with Y-Merge job structures.
  The PRNG (Pseudo-Random Number Generator) logic is based on the provided C++ code.
  """
  # Constants for PRNG and processing times
  MINPT = 1  # minimum processing time
  MAXPT = 20 # maximum processing time
  M_CONST = 2147483647 # Modulus for PRNG, 2^31 - 1

  def __init__(self, njob, opj, nmach, flex, initial_seed=None):
    """
    Initializes the DAGGenerator.

    Args:
      njob (int): Number of jobs.
      opj (int): Number of operations per job.
      nmach (int): Number of machines.
      flex (int): Number of possible machines per operation (flexibility).
      initial_seed (int, optional): The initial seed for the PRNG. 
                                    If None, uses current time.
    """
    self.njob = njob
    self.opj = opj
    self.nmach = nmach
    self.flex = flex

    self.X = 1 # Default PRNG state, will be overwritten by initial_seed
    self.used_seeds = set() # Tracks starting seeds used for instances

    if initial_seed is None:
      initial_seed = int(time.time())
    
    # Set the initial PRNG state X based on initial_seed
    if initial_seed <= 0:
      print(f"Warning: Initial seed {initial_seed} must be positive. Adjusting.")
      # This mimics the C++ code's behavior for seed <= 0, assuming X starts at 1
      # and then adds M_CONST. A more direct way for invalid seed might be
      # self.X = int(time.time()) % self.M_CONST; if self.X <=0: self.X = 1;
      # However, to stay close to original:
      temp_X_for_init = 1 # Default X before adjustment in C++
      self.X = (temp_X_for_init + self.M_CONST) if initial_seed <=0 else initial_seed
    else:
      self.X = initial_seed
    
    self.used_seeds.add(self.X) # Add the first starting seed
    # print(f"DAGGenerator initialized. First instance will start with seed: {self.X}")

  def _rnd_d(self):
    """
    Internal PRNG: Returns a pseudorandom number p such that 0 < p < 1.
    """
    a = 16807
    b = 127773 # q = M_CONST // a
    c = 2836   # r = M_CONST % a
    
    k = self.X // b
    self.X = a * (self.X % b) - k * c
    if self.X < 0:
      self.X += self.M_CONST
    return float(self.X) / float(self.M_CONST)

  def _rnd_int(self, a, b):
    """
    Internal PRNG: Returns a pseudorandom integer number between a and b (inclusive).
    """
    if a > b:
        # print(f"Warning: rnd_int called with a > b ({a}, {b}). Swapping them.")
        a, b = b, a # Or raise error, but for robustness, swap.
        
    range_size = b - a + 1
    start_val = a
    # The result of rnd_d() is in (0,1), so rnd_d() * range_size is in (0, range_size)
    # Adding start_val shifts it. floor gives an integer.
    r = int(math.floor(self._rnd_d() * range_size + start_val))
    
    # This check was in the original C++ code, relevant if 'a' is always > 0
    if r <= 0 and a > 0: 
      print("Maybe there was a problem with the "
            "pseudorandom generator (_rnd_int returned <= 0 for positive range).")
    
    # Ensure result is strictly within [a,b] due to potential floating point inaccuracies
    # or if rnd_d() could hypothetically return exactly 0 or 1 (though it shouldn't for this PRNG).
    return max(a, min(b, r))

  def generate_instance(self):
    """
    Generates a single FJSP instance.

    Returns:
      list: A list of strings, where each string is a line of the instance file.
    """
    seed_this_instance_started_with = self.X # Record the seed that starts this instance's generation
    instance_lines = []

    # --- Add header lines for the instance file ---
    # instance_lines.append(f"# Number of jobs: {self.njob}\n")
    # instance_lines.append(f"# Number of operations for each job: {self.opj}\n")
    # instance_lines.append(f"# Number of machines: {self.nmach}\n")
    # instance_lines.append(f"# Number of possible machines per operation: {self.flex}\n")
    # instance_lines.append(f"# Instance generated starting with internal seed: {seed_this_instance_started_with}\n")
    # instance_lines.append(f"# NOTE: Jobs are generated with Y-MERGE structure.\n")

    # --- Instance data generation ---
    nop = self.njob * self.opj
    dag = [[] for _ in range(nop)]
    arcs = 0
    
    # Matrix of processing times: prtime[machine_idx][operation_idx]
    prtime = [[0 for _ in range(nop)] for _ in range(self.nmach)]

    # DAG Generation Logic
    for i_job in range(self.njob):
        job_offset = i_job * self.opj

        if self.opj < 3:
            # Not enough operations for a Y-merge, create a linear path
            for k in range(self.opj - 1):
                op_from = job_offset + k
                op_to = job_offset + k + 1
                if 0 <= op_from < nop and 0 <= op_to < nop: # Bounds check
                    dag[op_from].append(op_to)
                    arcs += 1
        else:
            # Create a Y-merge structure for this job
            # 1. Decide lengths of Branch A, Branch B, and Common Path C
            # Ensure lenA >= 1 and lenA <= opj - 2 (to leave room for B and C, each at least 1)
            lenA = self._rnd_int(1, self.opj - 2)
            
            # Ensure lenB >= 1 and lenB <= opj - lenA - 1 (to leave room for C of at least 1)
            max_lenB = self.opj - lenA - 1
            if max_lenB < 1: max_lenB = 1 # Should not happen if opj >= 3 and lenA is chosen correctly
            lenB = self._rnd_int(1, max_lenB)
            
            lenC = self.opj - lenA - lenB
            if lenC < 0: # Should ideally not happen with correct bounds for lenA, lenB
                # print(f"Warning: Negative length for Common Path C ({lenC}). Adjusting.")
                lenC = 0 # Or re-evaluate lenA/lenB logic for edge cases.
                        # If lenC is 0, it means the merge op is the last op of the job.

            # 2. Identify key operation indices (0-indexed relative to job start)
            # Operations in Branch A: 0 to lenA-1
            # Operations in Branch B: lenA to lenA+lenB-1
            # Operations in Common Path C: lenA+lenB to opj-1

            last_op_branchA_rel = lenA - 1
            last_op_branchB_rel = lenA + lenB - 1
            first_op_common_rel = lenA + lenB # This is the merge operation

            # 3. Add Branch A edges (0 to lenA-2, connecting to next op in branch A)
            for j in range(lenA - 1):
                dag[job_offset + j].append(job_offset + j + 1)
                arcs += 1

            # 4. Add Branch B edges (lenA to lenA+lenB-2, connecting to next op in branch B)
            for j in range(lenB - 1):
                dag[job_offset + lenA + j].append(job_offset + lenA + j + 1)
                arcs += 1

            # 5. Add Merge edges (if branches exist and common path exists)
            # Last op of Branch A -> First op of Common Path
            # Last op of Branch B -> First op of Common Path
            if lenC > 0 : # Common path exists
                if lenA > 0: # Branch A exists
                    dag[job_offset + last_op_branchA_rel].append(job_offset + first_op_common_rel)
                    arcs += 1
                if lenB > 0: # Branch B exists
                    dag[job_offset + last_op_branchB_rel].append(job_offset + first_op_common_rel)
                    arcs += 1
            elif lenC == 0: # Merge op is the last op of the job.
                # This means last_op_branchA and last_op_branchB are effectively terminal for this job if no common path.
                # The problem description implies merge *into one*, then potentially more.
                # If lenC is 0, the "merge op" (first_op_common_rel) is opj. This is out of bounds.
                # The logic should ensure first_op_common_rel < opj if lenC > 0.
                # If lenC is 0, it means lenA + lenB = opj.
                # The merge point is effectively the end. The Y structure means two branches finish.
                # No explicit merge edges if there's no subsequent common path.
                # However, the problem implies they merge *into one*.
                # If opj = lenA + lenB, there's no "one" *after* the merge.
                # Let's assume the merge operation *is* part of the common path, so lenC must be >= 1.
                # The constraints for lenA and lenB already ensure opj - lenA - lenB (lenC) >= 1.
                # So, lenC will always be at least 1. The `if lenC > 0` block will always execute.
                pass


            # 6. Add Common Path C edges (first_op_common_rel to opj-2)
            for j in range(lenC - 1): # If lenC=1, this loop doesn't run (correct)
                dag[job_offset + first_op_common_rel + j].append(job_offset + first_op_common_rel + j + 1)
                arcs += 1
    
    # --- Format main parameters and DAG arcs into lines ---
    instance_lines.append(f"{nop} {arcs} {self.nmach}\n")
    for i_op_from in range(nop):
      for i_op_to in sorted(list(dag[i_op_from])): 
        instance_lines.append(f"{i_op_from} {i_op_to}\n")

    # --- Determine possible machines and processing times ---
    possmachs = [set() for _ in range(nop)]
    for i_op in range(nop):
      # Ensure unique machines are added, up to 'flex' or total 'nmach'
      # The original C++ just called insert 'flex' times, set handles uniqueness.
      for _ in range(self.flex):
        machine_idx = self._rnd_int(1, self.nmach) - 1 # 0-indexed machine
        possmachs[i_op].add(machine_idx)
    
    for i_mach_idx in range(self.nmach):
      for i_op_idx in range(nop):
        if i_mach_idx in possmachs[i_op_idx]:
          prtime[i_mach_idx][i_op_idx] = self._rnd_int(self.MINPT, self.MAXPT)
    
    # --- Format machine assignments and processing times into lines ---
    for i_op in range(nop):
      line_parts = [str(len(possmachs[i_op]))]
      for machine_idx in sorted(list(possmachs[i_op])):
        line_parts.append(str(machine_idx)) # 0-indexed machine
        line_parts.append(str(prtime[machine_idx][i_op]))
      instance_lines.append(" ".join(line_parts) + "\n")

    # --- Seed selection for the NEXT instance generation call ---
    # This logic mimics the original C++: after an instance is generated,
    # a new random number is picked (using the current, evolved PRNG state)
    # to be the starting seed for the next instance. This new seed is ensured
    # to be unique among previously *used starting seeds*.
    
    if len(self.used_seeds) < (self.M_CONST - 2): # Check if we can find a new seed
      next_starting_seed_candidate = self._rnd_int(1, self.M_CONST - 1) # Uses and modifies self.X
      
      attempts = 0
      # Max attempts to find a unique seed to prevent potential infinite loop
      # if PRNG behaves unexpectedly or used_seeds is very full.
      max_attempts_seed_search = (self.M_CONST // 100) if (self.M_CONST // 100) > 2000 else 2000


      while next_starting_seed_candidate in self.used_seeds and attempts < max_attempts_seed_search:
        next_starting_seed_candidate = self._rnd_int(1, self.M_CONST - 1) # Uses and modifies self.X
        attempts += 1
      
      if next_starting_seed_candidate in self.used_seeds: 
           print(f"Warning: Could not find a unique starting seed for the next instance after {max_attempts_seed_search} attempts. Using last candidate {next_starting_seed_candidate}, which may have been used before.")
      
      self.X = next_starting_seed_candidate 
      self.used_seeds.add(self.X) 
    else:
      print("Warning: used_seeds set is nearly full. Cannot guarantee unique starting seed for the next instance.")
      # Fallback: self.X is already the state after the last _rnd_int.
      # This self.X might already be in used_seeds. Add it if not, or warn.
      if self.X in self.used_seeds:
           print(f"Warning: Next instance's starting seed {self.X} (derived from PRNG evolution) has been used before as a starting seed.")
      else:
          self.used_seeds.add(self.X)
            
    return instance_lines

# Utility function for filename generation (can be outside the class)
def generate_filename_util(prefix, t_instance_num, total_instances):
  """
  Generates the output filename based on prefix, current instance number, 
  and total number of instances.
  """
  if total_instances == 1:
    return prefix
  elif total_instances < 10:
    return f"{prefix}{t_instance_num}"
  elif total_instances < 100:
    return f"{prefix}{t_instance_num:02d}"
  else:
    return f"{prefix}{t_instance_num:03d}"

def main():
  """
  Main function to demonstrate usage of DAGGenerator.
  Gets user input, creates instances, and writes them to files.
  """
  try:
    njob = int(input("Number of jobs: "))
    opj = int(input("Number of operations for each job: "))
    nmach = int(input("Number of machines: "))
    flex = int(input("Number of possible machines per operation: "))
    prefix = input("Instance file name (max. 100 chars): ")
    insts = int(input("Number of instances to create: "))
  except ValueError:
    print("Invalid input. Please enter integer numbers for numerical fields.")
    return
  except EOFError: # Handles Ctrl+D or unexpected end of input stream
    print("\nInput stream closed. Exiting.")
    return

  if njob <= 0 or opj <= 0 or nmach <= 0 or flex <= 0 or insts <= 0:
      print("All numerical inputs (jobs, operations per job, machines, flexibility, instances) must be positive.")
      return
  if opj < 3: # Constraint for Y-merge structure
      print("Warning: Number of operations per job is less than 3. "
            "Y-merge structure requires at least 3 operations. "
            "The generator will create linear paths for jobs instead.")
  if flex > nmach:
      print(f"Warning: Number of possible machines per operation ({flex}) "
            f"is greater than total machines ({nmach}). Effective flexibility will be capped at {nmach}.")


  # Initialize the DAGGenerator
  # The initial seed for the generator itself can be based on time or specified by user if needed.
  generator_initial_seed = int(time.time()) 
  print(f"DAGGenerator will be initialized with system time seed: {generator_initial_seed}")
  dag_generator = DAGGenerator(njob, opj, nmach, flex, initial_seed=generator_initial_seed)

  for t_counter in range(1, insts + 1):
    print(f"\nGenerating instance {t_counter} of {insts}...")
    
    # Generate the instance data (list of strings)
    instance_data_lines = dag_generator.generate_instance() 
    # The call above uses and updates dag_generator.X for the next instance.

    output_filename = generate_filename_util(prefix, t_counter, insts)
    try:
      with open(output_filename, "w") as outfile:
        for line in instance_data_lines:
          outfile.write(line) # Each line in instance_data_lines should already have '\n'
      print(f"Instance '{output_filename}' created successfully (Merge Y-Jobs).")
    except IOError as e:
      print(f"Error writing to file {output_filename}: {e}")
      break # Stop if a file write fails
  
  print("\nAll instances generated.")

if __name__ == "__main__":
  main()
