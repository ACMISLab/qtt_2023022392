/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6451
 * Dataset record id: teacher::codenet_135fcfcf7ef6bb08_variant_a::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_135fcfcf7ef6bb08_variant_a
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
int maximize_strided_gain(const int *cost, const int *gain, int n, int start, int stride, int budget, unsigned char *picked)
{
    if (cost == 0 || gain == 0 || picked == 0 || n <= 0 || budget <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        return 0;
    }

    int best_gain = 0;
    for (int i = start; i < n; i += stride) {
        int c = *(cost + i);
        if (c <= 0) {
            continue;
        }

        if (picked[i] == 0 && c <= budget) {
            picked[i] = 1;
            int sub_gain = maximize_strided_gain(cost, gain, n, i + stride, stride, budget - c, picked);
            int total_gain = gain[i] + sub_gain;
            if (total_gain > best_gain) {
                best_gain = total_gain;
            }
            picked[i] = 0;
        } else if (picked[i] != 0 && c > budget) {
            picked[i] = 0;
        }
    }

    return best_gain;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int maximize_strided_gain(const int *cost, const int *gain, int n, int start, int stride, int budget, unsigned char *picked)
{
    if (cost == 0 || gain == 0 || picked == 0 || n <= 0 || budget <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (start < 0) {
        start = 0;
    }
    if (start >= n) {
        return 0;
    }

    int best_gain = 0;
    if (stride == 1) {
        for (int base = start; base < n; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - base));
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);

            vint32m1_t vcost = __riscv_vle32_v_i32m1((const int32_t *)(cost + base), vl);
            vbool32_t m_pos = __riscv_vmsgt_vx_i32m1_b32(vcost, 0, vl);

            while (1) {
                long first = __riscv_vfirst_m_b32(m_pos, vl);
                if (first < 0) {
                    break;
                }

                int idx = base + (int)first;
                int c = cost[idx];

                if (picked[idx] == 0 && c <= budget) {
                    picked[idx] = 1;
                    int sub_gain = maximize_strided_gain(cost, gain, n, idx + 1, 1, budget - c, picked);
                    int total_gain = gain[idx] + sub_gain;
                    if (total_gain > best_gain) {
                        best_gain = total_gain;
                    }
                    picked[idx] = 0;
                } else if (picked[idx] != 0 && c > budget) {
                    picked[idx] = 0;
                }

                vbool32_t m_after = __riscv_vmsgtu_vx_u32m1_b32(vid, (uint32_t)first, vl);
                m_pos = __riscv_vmand_mm_b32(m_pos, m_after, vl);
            }

            base += (int)vl;
        }
    } else {
        for (int i = start; i < n; i += stride) {
            int c = cost[i];
            if (c <= 0) {
                continue;
            }

            if (picked[i] == 0 && c <= budget) {
                picked[i] = 1;
                int sub_gain = maximize_strided_gain(cost, gain, n, i + stride, stride, budget - c, picked);
                int total_gain = gain[i] + sub_gain;
                if (total_gain > best_gain) {
                    best_gain = total_gain;
                }
                picked[i] = 0;
            } else if (picked[i] != 0 && c > budget) {
                picked[i] = 0;
            }
        }
    }

    return best_gain;
}
