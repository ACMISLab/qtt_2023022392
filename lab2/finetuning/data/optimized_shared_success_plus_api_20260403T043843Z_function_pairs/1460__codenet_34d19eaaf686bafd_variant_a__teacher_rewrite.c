/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1460
 * Dataset record id: teacher::codenet_34d19eaaf686bafd_variant_a::grounded_direct_v1
 * sample_id: codenet_34d19eaaf686bafd_variant_a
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
int count_strided_quadruple_matches(const int *values, int n, int stride, int target, int *lane_hits, int lane_hits_len) {
    int total = 0;
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (lane_hits != 0 && lane_hits_len > 0) {
        for (int i = 0; i < lane_hits_len; ++i) {
            lane_hits[i] = 0;
        }
    }

    for (int base = 0; base < stride && base < n; ++base) {
        for (int i = base; i < n; i += stride) {
            for (int j = base; j < n; j += stride) {
                for (int k = base; k < n; k += stride) {
                    for (int l = base; l < n; l += stride) {
                        int sum = *(values + i) + *(values + j) + *(values + k) + *(values + l);
                        if (sum == target) {
                            ++total;
                            if (lane_hits != 0 && base < lane_hits_len) {
                                lane_hits[base] += 1;
                            }
                        }
                    }
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_quadruple_matches(const int *values, int n, int stride, int target, int *lane_hits, int lane_hits_len)
{
    int total = 0;
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    if (lane_hits != 0 && lane_hits_len > 0) {
        for (int i = 0; i < lane_hits_len; ++i) {
            lane_hits[i] = 0;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    const int32_t *v32 = (const int32_t *)values;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int base = 0; base < stride && base < n; ++base) {
        int *lane_hit_ptr = (lane_hits != 0 && base < lane_hits_len) ? (lane_hits + base) : (int *)0;
        int lane_len = (n - base + stride - 1) / stride;

        for (int i = base; i < n; i += stride) {
            int vi = values[i];
            for (int j = base; j < n; j += stride) {
                int vij = vi + values[j];
                for (int k = base; k < n; k += stride) {
                    int partial = vij + values[k];

                    vint32m1_t count_vec = vzero;
                    int remaining = lane_len;
                    int l = base;
                    while (remaining > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
                        vint32m1_t vs = __riscv_vlse32_v_i32m1(v32 + l, byte_stride, vl);
                        vint32m1_t vsum = __riscv_vadd_vx_i32m1(vs, partial, vl);
                        vbool32_t eq = __riscv_vmseq_vx_i32m1_b32(vsum, target, vl);
                        vint32m1_t inc = __riscv_vmerge_vxm_i32m1(vzero, 1, eq, vl);
                        count_vec = __riscv_vadd_vv_i32m1(count_vec, inc, vl);

                        remaining -= (int)vl;
                        l += (int)vl * stride;
                    }

                    vint32m1_t red = __riscv_vredsum_vs_i32m1_i32m1(count_vec, vzero, vlmax);
                    int32_t tmp[1];
                    __riscv_vse32_v_i32m1(tmp, red, 1);
                    int matches = (int)tmp[0];

                    total += matches;
                    if (lane_hit_ptr != 0) {
                        *lane_hit_ptr += matches;
                    }
                }
            }
        }
    }

    return total;
}
