"""Writes chapters/references.tex: IEEE style, numbered in order of first citation in the
chapters, with books and websites at the end (as the template asks)."""
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
CHAPTERS = ["ch1_introduction", "ch2_literature", "ch3_requirements", "ch4_design",
            "ch5_implementation", "ch6_testing", "ch7_results", "ch8_conclusion"]

REFS = {
    "masae2020": r"M. Masae, C. H. Glock and E. H. Grosse, ``Order picker routing in warehouses: A systematic literature review,'' \textit{International Journal of Production Economics}, vol. 224, Art. no. 107564, 2020.",
    "boysen2019": r"N. Boysen, R. de Koster and F. Weidinger, ``Warehousing in the e-commerce era: A survey,'' \textit{European Journal of Operational Research}, vol. 277, no. 2, pp. 396--411, 2019.",
    "deassis2025": r"R. F. de Assis, W. de Paula Ferreira and M. Ouhimmou, ``Order picking dataset from a warehouse of a footwear manufacturing company,'' \textit{Data in Brief}, vol. 61, Art. no. 111837, 2025.",
    "gomez2025": r"D. Gomez Gnone, R. F. de Assis, M. Ouhimmou and W. de Paula Ferreira, ``Enhancing warehouse efficiency: A study on storage allocation assignment in a footwear manufacturing company,'' \textit{IFAC-PapersOnLine}, vol. 59, no. 10, pp. 2485--2490, 2025.",
    "dunn2026exact": r"G. Dunn, ``Exact formulations for rectangular-warehouse single-picker routing with scattered storage in single-block and two-block layouts,'' arXiv:2604.27622, 2026.",
    "rojas2019": r"J. J. Rojas Reyes, E. L. Solano-Charris and J. R. Montoya-Torres, ``The storage location assignment problem: A literature review,'' \textit{International Journal of Industrial Engineering Computations}, vol. 10, no. 2, pp. 199--224, 2019.",
    "diefenbach2024": r"H. Diefenbach, E. H. Grosse and C. H. Glock, ``Human-and-cost-centric storage assignment optimization in picker-to-parts warehouses,'' \textit{European Journal of Operational Research}, vol. 315, no. 3, pp. 1049--1068, 2024.",
    "prunet2025": r"T. Prunet, N. Absi and D. Cattaruzza, ``The storage location assignment and picker routing problem: A generic branch-cut-and-price algorithm,'' \textit{European Journal of Operational Research}, vol. 327, no. 3, pp. 857--874, 2025.",
    "kirkpatrick1983": r"S. Kirkpatrick, C. D. Gelatt and M. P. Vecchi, ``Optimization by simulated annealing,'' \textit{Science}, vol. 220, no. 4598, pp. 671--680, 1983.",
    "bello2016": r"I. Bello, H. Pham, Q. V. Le, M. Norouzi and S. Bengio, ``Neural combinatorial optimization with reinforcement learning,'' arXiv:1611.09940, 2016.",
    "kool2019": r"W. Kool, H. van Hoof and M. Welling, ``Attention, learn to solve routing problems!,'' in \textit{Proc. International Conference on Learning Representations (ICLR)}, 2019.",
    "berto2025": r"F. Berto et al., ``RL4CO: An extensive reinforcement learning for combinatorial optimization benchmark,'' in \textit{Proc. ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD)}, 2025, pp. 5278--5289.",
    "mazyavkina2021": r"N. Mazyavkina, S. Sviridov, S. Ivanov and E. Burnaev, ``Reinforcement learning for combinatorial optimization: A survey,'' \textit{Computers \& Operations Research}, vol. 134, Art. no. 105400, 2021.",
    "wu2024": r"X. Wu et al., ``Neural combinatorial optimization algorithms for solving vehicle routing problems: A comprehensive survey with perspectives,'' arXiv:2406.00415, 2024.",
    "dunn2024drl": r"G. Dunn, H. Charkhgard, A. Eshragh, S. Mahmoudinazlou and E. Stojanovski, ``Deep reinforcement learning for picker routing problem in warehousing,'' arXiv:2402.03525, 2024.",
    "luttmann2025": r"L. Luttmann and L. Xie, ``Learning to solve the min-max mixed-shelves picker-routing problem via hierarchical and parallel decoding,'' arXiv:2502.10233, 2025.",
    "cals2021": r"B. Cals, Y. Zhang, R. Dijkman and C. van Dorst, ``Solving the online batching problem using deep reinforcement learning,'' \textit{Computers \& Industrial Engineering}, vol. 156, Art. no. 107221, 2021.",
    "waubert2022": r"C. Waubert de Puiseau et al., ``Dynamic storage location assignment in warehouses using deep reinforcement learning,'' \textit{Technologies}, vol. 10, no. 6, Art. no. 129, 2022.",
    "zhang2026": r"N. Zhang, Y. Zhang and J. Zhang, ``Dynamic storage space optimization for multi-AGV systems: A multi-task proximal policy optimization approach,'' \textit{Ain Shams Engineering Journal}, vol. 17, no. 1, Art. no. 103947, 2026.",
    "song2021ebm": r"Y. Song and D. P. Kingma, ``How to train your energy-based models,'' arXiv:2101.03288, 2021.",
    "haarnoja2017": r"T. Haarnoja, H. Tang, P. Abbeel and S. Levine, ``Reinforcement learning with deep energy-based policies,'' in \textit{Proc. International Conference on Machine Learning (ICML)}, 2017, pp. 1352--1361.",
    "haarnoja2018": r"T. Haarnoja, V. Pong, A. Zhou, M. Dalal, P. Abbeel and S. Levine, ``Composable deep reinforcement learning for robotic manipulation,'' in \textit{Proc. IEEE International Conference on Robotics and Automation (ICRA)}, 2018, pp. 6244--6251.",
    "zhang2025annealer": r"Y.-H. Zhang and M. Di Ventra, ``A generative neural annealer for black-box combinatorial optimization,'' arXiv:2505.09742, 2025.",
    "roodbergen2001": r"K. J. Roodbergen and R. de Koster, ``Routing methods for warehouses with multiple cross aisles,'' \textit{International Journal of Production Research}, vol. 39, no. 9, pp. 1865--1883, 2001.",
    "heldkarp1962": r"M. Held and R. M. Karp, ``A dynamic programming approach to sequencing problems,'' \textit{Journal of the Society for Industrial and Applied Mathematics}, vol. 10, no. 1, pp. 196--210, 1962.",
    "dekoster1999": r"R. de Koster, E. van der Poort and M. Wolters, ``Efficient orderbatching methods in warehouses,'' \textit{International Journal of Production Research}, vol. 37, no. 7, pp. 1479--1504, 1999.",
    "hinton2002": r"G. E. Hinton, ``Training products of experts by minimizing contrastive divergence,'' \textit{Neural Computation}, vol. 14, no. 8, pp. 1771--1800, 2002.",
    "tieleman2008": r"T. Tieleman, ``Training restricted Boltzmann machines using approximations to the likelihood gradient,'' in \textit{Proc. International Conference on Machine Learning (ICML)}, 2008, pp. 1064--1071.",
    "schulman2017": r"J. Schulman, F. Wolski, P. Dhariwal, A. Radford and O. Klimov, ``Proximal policy optimization algorithms,'' arXiv:1707.06347, 2017.",
    "vaswani2017": r"A. Vaswani et al., ``Attention is all you need,'' in \textit{Advances in Neural Information Processing Systems (NeurIPS)}, vol. 30, 2017, pp. 5998--6008.",
    "vanhasselt2016": r"H. van Hasselt, A. Guez and D. Silver, ``Deep reinforcement learning with double Q-learning,'' in \textit{Proc. AAAI Conference on Artificial Intelligence}, 2016, pp. 2094--2100.",
    # books and websites (listed last)
    "sutton2018": r"R. S. Sutton and A. G. Barto, \textit{Reinforcement Learning: An Introduction}, 2nd ed. Cambridge, MA, USA: MIT Press, 2018.",
    "ortools": r"L. Perron and V. Furnon, ``OR-Tools,'' Google. [Online]. Available: https://developers.google.com/optimization",
}
LAST = ["sutton2018", "ortools"]

text = "\n".join((HERE / "chapters" / f"{c}.tex").read_text(encoding="utf-8") for c in CHAPTERS)
order = []
for m in re.finditer(r"\\cite[pt]?\{([^}]*)\}", text):
    for k in m.group(1).split(","):
        k = k.strip()
        if k not in REFS:
            raise SystemExit(f"missing reference: {k}")
        if k not in order and k not in LAST:
            order.append(k)
cited_last = [k for k in LAST if re.search(r"\\cite[pt]?\{[^}]*\b" + k + r"\b", text)]
unused = [k for k in REFS if k not in order and k not in cited_last]
out = ["% Generated by make_references.py -- edit the entries there, not here.",
       "\\begin{thebibliography}{99}", ""]
for k in order + cited_last:
    out += [f"\\bibitem{{{k}}}", REFS[k], ""]
out.append("\\end{thebibliography}")
(HERE / "chapters" / "references.tex").write_text("\n".join(out) + "\n", encoding="utf-8")
print(len(order + cited_last), "references; not cited:", unused)
