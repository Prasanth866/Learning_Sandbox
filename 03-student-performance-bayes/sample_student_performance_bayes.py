"""
Sample code demonstrating the Student Performance Bayesian Network:
- Inspecting all nodes and their Markov blankets
- Full evidence conditioning across all observed nodes
- Running ALL inference techniques (Enum, VE, Rejection, LW, Gibbs)
- Backward / diagnostic inference (explaining away) across nodes
"""

from synthetic import student_network
from exact import enumeration_ask, variable_elimination
from sampling import rejection_sampling, likelihood_weighting, gibbs_sampling


def main():
    bn = student_network()
    print("=" * 65)
    print("STUDENT PERFORMANCE BAYESIAN NETWORK")
    print("=" * 65)

    all_nodes = bn.nodes
    print(f"\nAll Nodes in Network ({len(all_nodes)}):")
    for node in all_nodes:
        parents = bn.parents[node]
        children = bn.children[node]
        mb = bn.markov_blanket(node)
        states = bn.states[node]
        print(f"  • Node: {node:<12} States: {states}")
        print(f"    - Parents:        {parents if parents else '(Root node)'}")
        print(f"    - Children:       {children if children else '(Leaf node)'}")
        print(f"    - Markov Blanket: {sorted(mb)}")

    query_node = "FinalGrade"
    full_evidence = {
        "StudyTime": "Low",
        "Attendance": "Poor",
        "PriorGrade": "Low",
    }

    print("\n" + "=" * 65)
    print(f"SCENARIO A: Query '{query_node}' with Evidence on ALL other nodes")
    print(f"Evidence: {full_evidence}")
    print("=" * 65)

    n_samples = 10_000
    seed = 42

    res_enum = enumeration_ask(bn, query=query_node, evidence=full_evidence)

    res_ve = variable_elimination(bn, query=query_node, evidence=full_evidence)

    res_rej, diag_rej = rejection_sampling(
        bn, query=query_node, evidence=full_evidence, n_samples=n_samples, seed=seed, return_diagnostics=True
    )

    res_lw, diag_lw = likelihood_weighting(
        bn, query=query_node, evidence=full_evidence, n_samples=n_samples, seed=seed, return_diagnostics=True
    )

    res_gibbs = gibbs_sampling(
        bn, query=query_node, evidence=full_evidence, n_samples=n_samples, burn_in=1000, seed=seed
    )

    print(f"\n{'Inference Method':<24} | {'P(Fail)':<12} | {'P(Pass)':<12} | Notes")
    print("-" * 65)
    print(f"{'Exact: Enumeration':<24} | {res_enum['Fail']:<12.4f} | {res_enum['Pass']:<12.4f} | Full joint summation")
    print(f"{'Exact: Var Elimination':<24} | {res_ve['Fail']:<12.4f} | {res_ve['Pass']:<12.4f} | Factor operations")
    print(f"{'Approx: Rejection':<24} | {res_rej['Fail']:<12.4f} | {res_rej['Pass']:<12.4f} | Acc Rate: {diag_rej['acceptance_rate']:.2%}")
    print(f"{'Approx: Likelihood Wgt':<24} | {res_lw['Fail']:<12.4f} | {res_lw['Pass']:<12.4f} | ESS: {diag_lw['effective_sample_size']:.1f}")
    print(f"{'Approx: Gibbs (MCMC)':<24} | {res_gibbs['Fail']:<12.4f} | {res_gibbs['Pass']:<12.4f} | Burn-in: 1000")

    print("\n" + "=" * 65)
    print("SCENARIO B: Querying EVERY Node with Observable Evidence (VE)")
    print("=" * 65)

    partial_evidence = {"FinalGrade": "Fail", "Attendance": "Good"}
    print(f"Observed Evidence: {partial_evidence}\n")

    for node in all_nodes:
        if node in partial_evidence:
            print(f"Node '{node}' is FIXED as evidence: {partial_evidence[node]}")
        else:
            posterior = variable_elimination(bn, query=node, evidence=partial_evidence)
            dist_str = ", ".join(f"P({state})={prob:.3f}" for state, prob in posterior.items())
            print(f"P({node:<11} | evidence) -> {dist_str}")

    print("\n" + "=" * 65)
    print("SCENARIO C: Explaining Away Effect on Cause Nodes")
    print("=" * 65)

    p_fail = variable_elimination(bn, query="StudyTime", evidence={"FinalGrade": "Fail"})
    p_fail_poor_att = variable_elimination(bn, query="StudyTime", evidence={"FinalGrade": "Fail", "Attendance": "Poor"})

    print(f"P(StudyTime=Low | FinalGrade=Fail)                  : {p_fail['Low']:.4f}")
    print(f"P(StudyTime=Low | FinalGrade=Fail, Attendance=Poor): {p_fail_poor_att['Low']:.4f}")
    print("-> Notice: Knowing Attendance was Poor partially 'explains away' the failure,")
    print("   reducing the probability that StudyTime was Low.")


if __name__ == "__main__":
    main()
