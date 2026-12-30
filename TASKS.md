# Task catalog (120)

Core = independent small-instance oracle + generation smoke tests; Extended = generation/serialization smoke only. Trace marks optional intermediate supervision when available. All are implemented synthetic variants, not official datasets.

## sequence_memory

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `copy` | Core | No | Return sequence unchanged. |
| `reverse` | Core | No | Return reversed sequence. |
| `repeat_copy` | Core | No | Repeat entire sequence k times. |
| `delayed_copy` | Core | No | Recall sequence after explicit filler records. |
| `indexed_recall` | Core | No | Return element at zero-based index. |
| `n_back` | Extended | No | Return kth item counted backwards from end (k=1 is last). |

## associative_memory

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `associative_recall` | Core | No | Single exact key-value query. |
| `mqar` | Core | No | Return values in query order for distinct keys. |
| `fuzzy_recall` | Core | No | Lookup unique prefix of a composite key. |
| `noisy_recall` | Core | No | Single key query with interleaved tagged distractors. |
| `multi_hop` | Core | Yes | Follow directed successor edges exactly hops times. |
| `reverse_association` | Extended | No | Find key given a unique value. |

## selective_memory

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `selective_copy` | Core | No | Return elements flagged 1 in original order. |
| `masked_recall` | Extended | No | Return values at supplied indices. |
| `distractor_recall` | Extended | No | Recall one tagged needle among unrelated records. |
| `conditional_recall` | Extended | No | Return even-valued elements in original order. |
| `needle` | Extended | No | Return value of single tagged needle. |
| `multi_needle` | Extended | No | Return multiple needle values by needle ID. |

## dynamic_memory

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `memory_write` | Extended | Yes | Query key after initial writes. |
| `memory_update` | Core | Yes | Query latest forced changed value. |
| `memory_delete` | Core | Yes | Query deleted key (null). |
| `latest_value_recall` | Extended | Yes | Latest-write-wins retrieval. |
| `historical_recall` | Extended | Yes | Query value after specified historical operation (zero-based). |
| `variable_binding` | Extended | Yes | Bind destination to current source value; query destination. |

## compression_memory

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `sequence_compression` | Extended | No | Decode supplied run-length pairs to sequence; simple decompression variant. |
| `run_length_encoding` | Extended | No | Encode adjacent runs as [value,count]. |
| `frequency_summary` | Extended | No | Return sorted [value,count] histogram. |
| `set_representation` | Extended | No | Return sorted unique values. |
| `pattern_completion` | Extended | No | Extend a periodic sequence to total requested count. |
| `lossy_recall` | Extended | No | Retain only the specified last k elements. |

## episodic_memory

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `temporal_order_recall` | Extended | No | Compare event IDs: -1 before, 0 same, 1 after. |
| `event_recall` | Extended | No | Recall value by event ID. |
| `source_memory` | Extended | No | Recall source ID by event ID. |
| `first_occurrence` | Extended | No | Find first index of query value. |
| `last_occurrence` | Extended | No | Find last index of query value. |
| `context_dependent_recall` | Extended | No | Recall value using context and local index. |

## arithmetic

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `addition` | Core | No | Exact integer addition; decimal string output. |
| `subtraction` | Core | No | Exact signed subtraction; decimal string output. |
| `multiplication` | Core | No | Exact integer multiplication; decimal string output. |
| `division` | Extended | No | Floor division of positive integers; decimal string quotient. |
| `modulo` | Core | No | Positive integer remainder; decimal string output. |
| `gcd` | Core | Yes | Euclidean GCD; decimal string output. |

## sorting_search

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `sorting` | Core | Yes | Ascending sort; optional insertion-sort snapshots. |
| `argsort` | Extended | No | Stable sort indices, ties by original index. |
| `top_k` | Core | No | Top k values descending, duplicates retained. |
| `linear_search` | Extended | No | First matching index or -1. |
| `binary_search` | Core | Yes | First matching index in sorted array or -1, lower-bound algorithm. |
| `kth_order_statistic` | Extended | No | kth smallest value, k starts at 1. |

## string_algorithms

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `string_matching` | Core | No | All matching pattern start indices, overlapping allowed. |
| `kmp` | Extended | Yes | Same match objective with KMP prefix-function trace. |
| `longest_common_prefix` | Extended | No | Return longest common prefix sequence. |
| `edit_distance` | Extended | Yes | Unit-cost Levenshtein edit distance. |
| `palindrome_detection` | Extended | No | Test whole sequence palindrome. |
| `longest_common_subsequence` | Core | Yes | Return LCS length, not witness sequence. |

## data_structures

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `stack` | Core | Yes | LIFO; output each pop and peek; empty null. |
| `queue` | Core | Yes | FIFO; output each pop and peek; empty null. |
| `deque` | Extended | Yes | Default push right/pop left; supports push left/pop right. |
| `priority_queue` | Core | Yes | Min-priority queue; output min on pop/peek. |
| `hash_table` | Core | Yes | set/del/get; output get results including null. |
| `union_find` | Core | Yes | Union plus connectivity queries (booleans). |

## graph_algorithms

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `bfs` | Core | Yes | Undirected reachable BFS order, ascending neighbor tie break. |
| `dfs` | Extended | Yes | Undirected reachable DFS order, ascending neighbor tie break. |
| `shortest_path` | Core | Yes | Dijkstra distances from source in connected positively weighted graph. |
| `minimum_spanning_tree` | Extended | Yes | Kruskal minimum spanning tree edges in selection order; tie break weight,u,v. |
| `topological_sort` | Extended | Yes | Lexicographically smallest Kahn topological order of DAG. |
| `connected_components` | Extended | No | Sorted nodes within components, components ordered by smallest node. |

## dynamic_programming

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `fibonacci` | Extended | Yes | F(n) decimal string for F(0)=0, F(1)=1. |
| `knapsack` | Core | Yes | Exact 0/1 maximum knapsack value; items [weight,value]. |
| `coin_change` | Extended | Yes | Min number of unlimited coins for amount, -1 if infeasible. |
| `matrix_chain_multiplication` | Extended | Yes | Min scalar multiplications for matrix chain, dimensions given. |
| `lis` | Core | Yes | Length of strictly increasing subsequence. |
| `maximum_subarray` | Extended | Yes | Maximum sum of nonempty contiguous subarray. |

## combinatorial_optimization

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `tsp` | Extended | No | Exact minimum directed tour cost starting/ending at 0; n<=8. |
| `graph_coloring` | Extended | No | Exact chromatic number for undirected graph; n<=8. |
| `job_scheduling` | Extended | No | Maximum number of non-overlapping intervals (single machine, touching allowed). |
| `assignment_problem` | Extended | No | Exact minimum square assignment cost; n<=8. |
| `subset_sum` | Extended | No | Exact subset-sum feasibility, each item used at most once. |
| `sat` | Extended | No | 3-literal CNF satisfiability; variable indices start at 1, negative means negated. |

## formal_language

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `parity` | Core | No | Count 1s mod 2. |
| `modulo_counting` | Extended | No | Count 1s modulo supplied k. |
| `dyck` | Core | Yes | Validate mixed two-type balanced parentheses. |
| `anbn` | Core | No | Validate exact a^n b^n, n>=1. |
| `anbncn` | Core | No | Validate exact a^n b^n c^n, n>=1. |
| `regular_language` | Extended | Yes | Run supplied DFA and decide membership. |

## logical_reasoning

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `boolean_evaluation` | Core | No | Evaluate explicit nested Boolean expressions with and/or/xor/not. |
| `propositional_logic` | Extended | No | Evaluate Boolean expression with supplied variable assignment. |
| `deductive_reasoning` | Extended | Yes | Implication-chain reachability from given fact. |
| `inductive_reasoning` | Extended | No | Infer restricted integer linear function from distinct examples. |
| `transitive_reasoning` | Extended | Yes | Directed relation reachability (transitive closure). |
| `constraint_reasoning` | Extended | No | XOR binary constraints feasibility. |

## state_tracking

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `finite_state_machine` | Extended | Yes | Simulate supplied transition table, initial state 0. |
| `counter_tracking` | Extended | Yes | Accumulate signed increments from 0. |
| `entity_tracking` | Extended | Yes | Apply entity attribute assignments and answer query. |
| `permutation_tracking` | Core | Yes | Track full permutation under index swaps. |
| `object_swapping` | Extended | Yes | Track swaps and answer one final position. |
| `group_composition` | Extended | Yes | Add elements in cyclic group mod n. |

## program_execution

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `assignment_execution` | Extended | Yes | Simple x += k assignments; return x. |
| `conditional_execution` | Extended | Yes | Conditional x += k if even, else x -= k; return x. |
| `loop_execution` | Extended | Yes | Repeat x += y k times; return x. |
| `nested_loop` | Extended | Yes | Nested loops adding fixed y; return x. |
| `recursion` | Extended | Yes | Evaluate factorial recursion, exact decimal string. |
| `program_trace_prediction` | Core | No | Return [x,y] after every DSL operation; modulo 1000003 after each. |

## compositional_generalization

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `function_composition` | Core | Yes | Apply sequence operations in given order. |
| `nested_expression` | Extended | Yes | Evaluate nested arithmetic expression encoded as AST. |
| `compositional_commands` | Extended | Yes | Longer composition command variant. |
| `unseen_operation_combination` | Extended | Yes | Operation combinations: train within-group / OOD across-group adjacency. |
| `recursive_composition` | Extended | Yes | Repeat selected operation pipeline twice. |
| `multi_algorithm_pipeline` | Extended | Yes | Multi-operation pipeline; same primitives as function composition. |

## in_context_learning

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `linear_regression` | Extended | No | Infer affine integer polynomial from examples (no noise). |
| `polynomial_regression` | Extended | No | Infer polynomial of degree <=2 (no noise). |
| `symbol_mapping` | Extended | No | Infer random bijection; exact lookup of supplied mapping. |
| `rule_induction` | Extended | No | Restricted affine rule induction variant. |
| `pattern_extrapolation` | Extended | No | Infer supplied-period pattern; return next period. |
| `few_shot_classification` | Extended | No | Threshold classifier with possible label flip; query outside demonstration range. |

## spatial_geometric

| Task | Tier | Trace | Exact target / convention |
|---|---|---|---|
| `grid_navigation` | Extended | No | Sum grid moves from origin; no obstacles. |
| `maze_solving` | Extended | No | Shortest 4-neighbor path length, -1 if unreachable; 1=wall. |
| `coordinate_tracking` | Extended | No | Track coordinate increments; same primitives as navigation. |
| `rotation_reflection` | Extended | No | Apply 90-degree CCW rotation or reflection across x-axis. |
| `convex_hull` | Extended | No | Convex hull CCW from lexicographically smallest vertex; omit collinear interior points. |
| `segment_intersection` | Extended | No | Closed segment intersection, including touching/degenerate cases. |
