/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4413
 * Dataset record id: teacher::codenet_aaed5af32f14e447_variant_a::grounded_direct_v1
 * sample_id: codenet_aaed5af32f14e447_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int compact_stride_candidates(int *values, int n, int *selected_idx, int max_selected, unsigned char *active, long long *selected_sum) {
    int i, j;
    int count = 0;
    long long sum = 0;

    if (n <= 0) {
        if (selected_sum) {
            *selected_sum = 0;
        }
        return 0;
    }

    for (i = 0; i < n; ++i) {
        active[i] = 1;
    }

    for (i = 1; i < n; ++i) {
        if (active[i] && values[i] > values[i - 1]) {
            if (count < max_selected) {
                selected_idx[count] = i;
            }
            ++count;
            sum += values[i];

            for (j = i * 2; j < n; j += i) {
                if (active[j]) {
                    values[j] -= values[i] / (1 + (j - i) / i);
                    if (values[j] <= 0) {
                        active[j] = 0;
                    }
                }
            }
        } else if (active[i]) {
            values[i] += values[i - 1] / (i + 1);
        }
    }

    if (selected_sum) {
        *selected_sum = sum;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compact_stride_candidates(int *values, int n, int *selected_idx, int max_selected, unsigned char *active, long long *selected_sum)
{
    int count = 0;
    long long sum = 0;

    if (n <= 0) {
        if (selected_sum) {
            *selected_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        active[i] = 1;
    }

    for (int i = 1; i < n; ++i) {
        if (active[i] && values[i] > values[i - 1]) {
            if (count < max_selected) {
                selected_idx[count] = i;
            }
            ++count;
            sum += (long long)values[i];

            if (i == 1) {
                int base = values[i];
                int j = 2;
                while (j < n) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(n - j));

                    vint32m1_t vvals = __riscv_vle32_v_i32m1(values + j, vl);
                    vuint8mf4_t vact = __riscv_vle8_v_u8mf4((const uint8_t *)(active + j), vl);
                    vbool32_t m_act = __riscv_vmsne_vx_u8mf4_b32(vact, (uint8_t)0, vl);

                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t vj_u32 = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
                    vint32m1_t vj = __riscv_vreinterpret_v_u32m1_i32m1(vj_u32);
                    vint32m1_t vq = __riscv_vdiv_vv_i32m1(__riscv_vmv_v_x_i32m1(base, vl), vj, vl);
                    vint32m1_t vnew = __riscv_vsub_vv_i32m1(vvals, vq, vl);
                    vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vvals, vnew, m_act, vl);

                    __riscv_vse32_v_i32m1(values + j, vout, vl);

                    vbool32_t m_deact =
                        __riscv_vmand_mm_b32(m_act, __riscv_vmsle_vx_i32m1_b32(vout, 0, vl), vl);
                    __riscv_vse8_v_u8mf4_m(m_deact, (uint8_t *)(active + j), __riscv_vmv_v_x_u8mf4(0, vl), vl);
                    j += (int)vl;
                }
            } else {
                for (int j = i * 2; j < n; j += i) {
                    if (active[j]) {
                        values[j] -= values[i] / (1 + (j - i) / i);
                        if (values[j] <= 0) {
                            active[j] = 0;
                        }
                    }
                }
            }
        } else if (active[i]) {
            values[i] += values[i - 1] / (i + 1);
        }
    }

    if (selected_sum) {
        *selected_sum = sum;
    }
    return count;
}
