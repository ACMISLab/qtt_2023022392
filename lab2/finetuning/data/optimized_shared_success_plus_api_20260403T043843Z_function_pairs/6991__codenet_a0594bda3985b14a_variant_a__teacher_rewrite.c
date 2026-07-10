/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6991
 * Dataset record id: teacher::codenet_a0594bda3985b14a_variant_a::grounded_direct_v1
 * sample_id: codenet_a0594bda3985b14a_variant_a
 * split: val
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
int count_progressive_quadruples(const int *values, int n, int stride, int tolerance, int *peak_cost) {
    int total = 0;
    int best = 0;
    int has_best = 0;

    if (values == 0 || n < 4 || stride <= 0) {
        if (peak_cost) {
            *peak_cost = 0;
        }
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        int v0 = *(values + i);
        for (int j = i + stride; j < n; j += stride) {
            int v1 = *(values + j);
            if (v1 < v0) {
                continue;
            }

            for (int k = j + stride; k < n; k += stride) {
                int v2 = *(values + k);
                if (v2 < v1 || v2 - v0 > tolerance) {
                    continue;
                }

                for (int t = k + stride; t < n; t += stride) {
                    int v3 = *(values + t);
                    if (v3 < v2) {
                        continue;
                    }
                    if (v3 - v0 <= tolerance) {
                        int cost = (v0 + v1 + v2 + v3) - (v3 - v0);
                        total++;
                        if (!has_best || cost > best) {
                            best = cost;
                            has_best = 1;
                        }
                    }
                }
            }
        }
    }

    if (peak_cost) {
        *peak_cost = has_best ? best : 0;
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_progressive_quadruples(const int *values, int n, int stride, int tolerance, int *peak_cost)
{
    int total = 0;
    int best = 0;
    int has_best = 0;

    if (values == 0 || n < 4 || stride <= 0) {
        if (peak_cost) {
            *peak_cost = 0;
        }
        return 0;
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int i = 0; i < n; ++i) {
        int v0 = values[i];
        int upper = v0 + tolerance;

        for (int j = i + stride; j < n; j += stride) {
            int v1 = values[j];
            if (v1 < v0) {
                continue;
            }

            for (int k = j + stride; k < n; k += stride) {
                int v2 = values[k];
                if (v2 < v1 || v2 - v0 > tolerance) {
                    continue;
                }

                int start = k + stride;
                if (start >= n) {
                    continue;
                }

                int count = ((n - 1) - start) / stride + 1;
                size_t vl = __riscv_vsetvl_e32m1((size_t)count);

                vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1(0, vl);

                int idx = 0;
                int full = (count / (int)vl) * (int)vl;
                for (; idx < full; idx += (int)vl) {
                    const int32_t *base = (const int32_t *)(values + start + idx * stride);
                    vint32m1_t vv3 = __riscv_vlse32_v_i32m1(base, byte_stride, vl);

                    vbool32_t m_ge = __riscv_vmsge_vx_i32m1_b32(vv3, v2, vl);
                    vbool32_t m_le = __riscv_vmsle_vx_i32m1_b32(vv3, upper, vl);
                    vbool32_t m = __riscv_vmand_mm_b32(m_ge, m_le, vl);

                    vcnt = __riscv_vadd_vx_u32m1_m(m, vcnt, 1u, vl);
                }

                unsigned int count_vec = 0;
                if (full != 0) {
                    vuint32m1_t z = __riscv_vmv_v_x_u32m1(0, vl);
                    vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(vcnt, z, vl);
                    uint32_t tmp;
                    __riscv_vse32_v_u32m1(&tmp, red, 1);
                    count_vec = (unsigned int)tmp;
                }

                int count_tail = 0;
                for (; idx < count; ++idx) {
                    int v3 = values[start + idx * stride];
                    if (v3 >= v2 && v3 <= upper) {
                        count_tail++;
                    }
                }

                int count_all = (int)count_vec + count_tail;
                if (count_all != 0) {
                    total += count_all;

                    int cost = v0 + v1;
                    cost += v2;
                    cost += v0;

                    if (!has_best || cost > best) {
                        best = cost;
                        has_best = 1;
                    }
                }
            }
        }
    }

    if (peak_cost) {
        *peak_cost = has_best ? best : 0;
    }
    return total;
}
