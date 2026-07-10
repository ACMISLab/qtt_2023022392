/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6140
 * Dataset record id: teacher::codenet_8824b40b949f0ffa_variant_a::whitelist_strict_v1
 * sample_id: codenet_8824b40b949f0ffa_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_int
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
int constrained_relax_with_stride(
    const int *graph,
    int nV,
    int src,
    int dest,
    int max_steps,
    int budget,
    int *visited,
    int *best_cost,
    int *even_index_cost_sum
) {
    int i, step, u, v;
    int rounds;
    int inf;

    if (!graph || !visited || !best_cost || nV <= 0 || src < 0 || src >= nV || dest < 0 || dest >= nV) {
        if (even_index_cost_sum) {
            *even_index_cost_sum = 0;
        }
        return -1;
    }

    if (budget < 0) {
        inf = 2147483647;
    } else if (budget == 2147483647) {
        inf = 2147483647;
    } else {
        inf = budget + 1;
    }

    for (i = 0; i < nV; ++i) {
        visited[i] = 0;
        best_cost[i] = inf;
    }

    visited[src] = 1;
    best_cost[src] = 0;

    rounds = (max_steps > 0) ? max_steps : (nV - 1);

    for (step = 0; step < rounds; ++step) {
        int changed = 0;

        for (u = 0; u < nV; ++u) {
            int base = best_cost[u];
            const int *row;

            if (base > budget) {
                continue;
            }

            row = graph + u * nV;
            for (v = 0; v < nV; ++v) {
                int w = row[v];
                int cand;

                if (w < 0) {
                    continue;
                }

                cand = base + w;
                if (cand <= budget && cand < best_cost[v]) {
                    best_cost[v] = cand;
                    visited[v] = 1;
                    changed = 1;
                }
            }
        }

        if (!changed) {
            break;
        }
    }

    if (even_index_cost_sum) {
        int sum = 0;
        for (i = 0; i < nV; i += 2) {
            if (visited[i] && best_cost[i] <= budget) {
                sum += best_cost[i];
            }
        }
        *even_index_cost_sum = sum;
    }

    if (visited[dest] && best_cost[dest] <= budget) {
        return best_cost[dest];
    }

    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int constrained_relax_with_stride(const int *graph, int nV, int src, int dest, int max_steps, int budget, int *visited, int *best_cost, int *even_index_cost_sum)
{
    int i, step, u;
    int rounds;
    int inf;

    if (!graph || !visited || !best_cost || nV <= 0 || src < 0 || src >= nV || dest < 0 || dest >= nV) {
        if (even_index_cost_sum) {
            *even_index_cost_sum = 0;
        }
        return -1;
    }

    if (budget < 0) {
        inf = 2147483647;
    } else if (budget == 2147483647) {
        inf = 2147483647;
    } else {
        inf = budget + 1;
    }

    const size_t vn = (size_t)nV;
    const size_t vl = __riscv_vsetvl_e32m1(vn);
    const size_t limit = (vn / vl) * vl;
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
    vint32m1_t vinf = __riscv_vmv_v_x_i32m1(inf, vl);

    for (size_t idx = 0; idx < limit; idx += vl) {
        __riscv_vse32_v_i32m1(visited + idx, vzero, vl);
        __riscv_vse32_v_i32m1(best_cost + idx, vinf, vl);
    }
    for (size_t idx = limit; idx < vn; ++idx) {
        visited[idx] = 0;
        best_cost[idx] = inf;
    }

    visited[src] = 1;
    best_cost[src] = 0;

    rounds = (max_steps > 0) ? max_steps : (nV - 1);

    for (step = 0; step < rounds; ++step) {
        vint32m1_t vchanged = vzero;
        int changed_scalar = 0;

        for (u = 0; u < nV; ++u) {
            int base = best_cost[u];
            const int *row;

            if (base > budget) {
                continue;
            }

            row = graph + u * nV;
            for (size_t v = 0; v < limit; v += vl) {
                vint32m1_t vw = __riscv_vle32_v_i32m1((const int32_t *)(row + v), vl);
                vint32m1_t vbest = __riscv_vle32_v_i32m1((const int32_t *)(best_cost + v), vl);
                vint32m1_t vcand = __riscv_vadd_vx_i32m1(vw, base, vl);

                vbool32_t mwneg = __riscv_vmslt_vx_i32m1_b32(vw, 0, vl);
                vint32m1_t vtmp = __riscv_vmerge_vvm_i32m1(vcand, vbest, mwneg, vl);

                vbool32_t mbudget = __riscv_vmsle_vx_i32m1_b32(vcand, budget, vl);
                vint32m1_t vtmp2 = __riscv_vmerge_vvm_i32m1(vbest, vtmp, mbudget, vl);

                vbool32_t mlt = __riscv_vmslt_vv_i32m1_b32(vcand, vbest, vl);
                vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(vbest, vtmp2, mlt, vl);

                vbool32_t mupdate = __riscv_vmsne_vv_i32m1_b32(vnew, vbest, vl);

                __riscv_vse32_v_i32m1(best_cost + v, vnew, vl);

                vint32m1_t vvis = __riscv_vle32_v_i32m1((const int32_t *)(visited + v), vl);
                vvis = __riscv_vmerge_vxm_i32m1(vvis, 1, mupdate, vl);
                __riscv_vse32_v_i32m1(visited + v, vvis, vl);

                vchanged =
                    __riscv_vadd_vv_i32m1(vchanged, __riscv_vmerge_vxm_i32m1(vzero, 1, mupdate, vl), vl);
            }

            for (size_t v = limit; v < vn; ++v) {
                int w = row[v];
                if (w < 0) {
                    continue;
                }
                int cand = base + w;
                if (cand <= budget && cand < best_cost[v]) {
                    best_cost[v] = cand;
                    visited[v] = 1;
                    changed_scalar = 1;
                }
            }
        }

        int changed = (__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vchanged, vzero, vl)) != 0) ||
                      changed_scalar;
        if (!changed) {
            break;
        }
    }

    if (even_index_cost_sum) {
        int sum = 0;
        const size_t count = (vn + 1) / 2;
        const size_t vl2 = __riscv_vsetvl_e32m1(count);
        const size_t limit2 = (count / vl2) * vl2;
        const ptrdiff_t stride2 = (ptrdiff_t)(2 * sizeof(int));

        vint32m1_t vzero2 = __riscv_vmv_v_x_i32m1(0, vl2);
        vint32m1_t vsum = vzero2;

        for (size_t j = 0; j < limit2; j += vl2) {
            vint32m1_t vvis = __riscv_vlse32_v_i32m1(visited + (ptrdiff_t)(2 * j), stride2, vl2);
            vint32m1_t vbest = __riscv_vlse32_v_i32m1(best_cost + (ptrdiff_t)(2 * j), stride2, vl2);

            vbool32_t mvis = __riscv_vmsne_vx_i32m1_b32(vvis, 0, vl2);
            vint32m1_t vsel = __riscv_vmerge_vvm_i32m1(vzero2, vbest, mvis, vl2);
            vbool32_t mbudget = __riscv_vmsle_vx_i32m1_b32(vbest, budget, vl2);
            vsel = __riscv_vmerge_vvm_i32m1(vzero2, vsel, mbudget, vl2);

            vsum = __riscv_vadd_vv_i32m1(vsum, vsel, vl2);
        }

        sum = (int)__riscv_vmv_x_s_i32m1_i32(__riscv_vredsum_vs_i32m1_i32m1(vsum, vzero2, vl2));

        for (size_t j = limit2; j < count; ++j) {
            size_t idx = 2 * j;
            if (visited[idx] && best_cost[idx] <= budget) {
                sum += best_cost[idx];
            }
        }
        *even_index_cost_sum = sum;
    }

    if (visited[dest] && best_cost[dest] <= budget) {
        return best_cost[dest];
    }

    return -1;
}
