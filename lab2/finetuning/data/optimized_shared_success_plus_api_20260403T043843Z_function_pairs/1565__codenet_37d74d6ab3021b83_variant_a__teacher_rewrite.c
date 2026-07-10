/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1565
 * Dataset record id: teacher::codenet_37d74d6ab3021b83_variant_a::grounded_direct_v1
 * sample_id: codenet_37d74d6ab3021b83_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
 * profile_bucket: vec1d_fp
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
int weighted_step_closure(const unsigned char *digraph, const float *node_weight,
                          unsigned char *active, int nodes, int max_rounds,
                          int stride, float threshold) {
    int round, t, s, offset;
    int activated_total = 0;

    if (!digraph || !node_weight || !active || nodes <= 0 || max_rounds <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (round = 0; round < max_rounds; ++round) {
        int changed = 0;

        for (t = 0; t < nodes; ++t) {
            float support = 0.0f;

            if (active[t]) {
                continue;
            }

            for (offset = 0; offset < stride && offset < nodes; ++offset) {
                for (s = offset; s < nodes; s += stride) {
                    if (active[s] && digraph[s * nodes + t]) {
                        support += node_weight[s];
                    }
                }
            }

            if (support >= threshold) {
                active[t] = 1;
                ++changed;
            }
        }

        activated_total += changed;
        if (changed == 0) {
            break;
        }
    }

    return activated_total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int weighted_step_closure(const unsigned char *digraph, const float *node_weight, unsigned char *active, int nodes, int max_rounds, int stride, float threshold)
{
    int round, t, offset;
    int activated_total = 0;

    if (!digraph || !node_weight || !active || nodes <= 0 || max_rounds <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    for (round = 0; round < max_rounds; ++round) {
        int changed = 0;

        for (t = 0; t < nodes; ++t) {
            float support = 0.0f;

            if (active[t]) {
                continue;
            }

            const int limit_offset = stride < nodes ? stride : nodes;

            const size_t vlmax = __riscv_vsetvl_e32m1((size_t)nodes);
            vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

            if (stride == 1) {
                int s = 0;
                const ptrdiff_t dg_stride = (ptrdiff_t)nodes;
                while (s < nodes) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(nodes - s));
                    const vfloat32m1_t vw = __riscv_vle32_v_f32m1(node_weight + s, vl);

                    const vuint8mf4_t vact = __riscv_vle8_v_u8mf4(active + s, vl);
                    const vuint8mf4_t vedg = __riscv_vlse8_v_u8mf4(
                        digraph + (size_t)s * (size_t)nodes + (size_t)t, dg_stride, vl);

                    const vbool32_t m = __riscv_vmand_mm_b32(
                        __riscv_vmsne_vx_u8mf4_b32(vact, 0, vl),
                        __riscv_vmsne_vx_u8mf4_b32(vedg, 0, vl), vl);

                    vacc = __riscv_vfadd_vv_f32m1_m(m, vacc, vw, vl);
                    s += (int)vl;
                }
            } else {
                const ptrdiff_t w_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(float);
                const ptrdiff_t a_stride = (ptrdiff_t)stride;
                const ptrdiff_t dg_stride = (ptrdiff_t)stride * (ptrdiff_t)nodes;

                for (offset = 0; offset < limit_offset; ++offset) {
                    int s = offset;
                    while (s < nodes) {
                        int remaining = nodes - s;
                        int count = (remaining + stride - 1) / stride;
                        size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                        const vfloat32m1_t vw =
                            __riscv_vlse32_v_f32m1(node_weight + s, w_stride, vl);
                        const vuint8mf4_t vact = __riscv_vlse8_v_u8mf4(active + s, a_stride, vl);
                        const vuint8mf4_t vedg = __riscv_vlse8_v_u8mf4(
                            digraph + (size_t)s * (size_t)nodes + (size_t)t, dg_stride, vl);

                        const vbool32_t m = __riscv_vmand_mm_b32(
                            __riscv_vmsne_vx_u8mf4_b32(vact, 0, vl),
                            __riscv_vmsne_vx_u8mf4_b32(vedg, 0, vl), vl);

                        vacc = __riscv_vfadd_vv_f32m1_m(m, vacc, vw, vl);
                        s += (int)vl * stride;
                    }
                }
            }

            const vfloat32m1_t v0 = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
            const vfloat32m1_t vsum = __riscv_vfredosum_vs_f32m1_f32m1(vacc, v0, vlmax);
            __riscv_vse32_v_f32m1(&support, vsum, 1);

            if (support >= threshold) {
                active[t] = 1;
                ++changed;
            }
        }

        activated_total += changed;
        if (changed == 0) {
            break;
        }
    }

    return activated_total;
}
