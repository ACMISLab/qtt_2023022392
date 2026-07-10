/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4067
 * Dataset record id: teacher::codenet_9cd00ef54c615ccd_variant_a::grounded_direct_v1
 * sample_id: codenet_9cd00ef54c615ccd_variant_a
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
int count_strided_reduction_ways(const int *steps, int step_len, int stride, int target, int depth) {
    if (steps == 0 || step_len <= 0 || stride <= 0 || target < 0 || target > 2048 || depth < 0) return 0;
    if (depth == 0) return target == 0 ? 1 : 0;

    long long prev[2049];
    long long curr[2049];

    for (int r = 0; r <= target; ++r) prev[r] = 0;
    prev[target] = 1;

    for (int d = 0; d < depth; ++d) {
        for (int r = 0; r <= target; ++r) curr[r] = 0;

        for (int rem = 0; rem <= target; ++rem) {
            long long ways = prev[rem];
            if (ways == 0) continue;

            int limit = step_len < 10 ? step_len : 10;
            for (int j = 0; j < limit; ++j) {
                int idx = (d + j) % step_len;
                int raw = *(steps + idx * stride);
                int step = raw >= 0 ? raw : -raw;
                step %= 11;

                if ((raw & 1) == 0 && step < rem) {
                    step += 1;
                } else if ((j & 1) == 1 && step > 0) {
                    step -= 1;
                }

                if (step <= rem) {
                    long long v = curr[rem - step] + ways;
                    curr[rem - step] = v > 2147483647LL ? 2147483647LL : v;
                }
            }
        }

        for (int r = 0; r <= target; ++r) prev[r] = curr[r];
    }

    return (int)prev[0];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_strided_reduction_ways(const int *steps, int step_len, int stride, int target, int depth)
{
    if (steps == 0 || step_len <= 0 || stride <= 0 || target < 0 || target > 2048 || depth < 0) return 0;
    if (depth == 0) return target == 0 ? 1 : 0;

    int buf0[2049];
    int buf1[2049];
    int *prev = buf0;
    int *curr = buf1;

    const int n = target + 1;

    {
        int i = 0;
        while (i < n) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
            vuint32m1_t vz = __riscv_vmv_v_x_u32m1(0, vl);
            __riscv_vse32_v_u32m1((uint32_t *)(prev + i), vz, vl);
            i += (int)vl;
        }
    }
    prev[target] = 1;

    for (int d = 0; d < depth; ++d) {
        {
            int i = 0;
            while (i < n) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
                vuint32m1_t vz = __riscv_vmv_v_x_u32m1(0, vl);
                __riscv_vse32_v_u32m1((uint32_t *)(curr + i), vz, vl);
                i += (int)vl;
            }
        }

        const int limit = step_len < 10 ? step_len : 10;

        for (int j = 0; j < limit; ++j) {
            int idx = d + j;
            if (idx >= step_len) idx %= step_len;

            int raw = *(steps + (ptrdiff_t)idx * (ptrdiff_t)stride);
            int step0 = raw >= 0 ? raw : -raw;
            step0 %= 11;

            if ((raw & 1) == 0) {
                const int shift = step0 + 1;
                const int len = n - shift;
                if (len > 0) {
                    int i = 0;
                    while (i < len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
                        vuint32m1_t vc = __riscv_vle32_v_u32m1((const uint32_t *)(curr + i), vl);
                        vuint32m1_t vp = __riscv_vle32_v_u32m1((const uint32_t *)(prev + i + shift), vl);
                        vuint32m1_t vs = __riscv_vadd_vv_u32m1(vc, vp, vl);
                        vs = __riscv_vminu_vx_u32m1(vs, 0x7fffffffU, vl);
                        __riscv_vse32_v_u32m1((uint32_t *)(curr + i), vs, vl);
                        i += (int)vl;
                    }
                }

                if (step0 <= target) {
                    const int j_odd = j & 1;
                    if (j_odd && step0 > 0) {
                        long long v0 = (long long)curr[0] + (long long)prev[step0 - 1];
                        curr[0] = (int)(v0 > 2147483647LL ? 2147483647LL : v0);
                        if (target >= 1) {
                            long long v1 = (long long)curr[1] + (long long)prev[step0];
                            curr[1] = (int)(v1 > 2147483647LL ? 2147483647LL : v1);
                        }
                    } else {
                        long long v = (long long)curr[0] + (long long)prev[step0];
                        curr[0] = (int)(v > 2147483647LL ? 2147483647LL : v);
                    }
                }
            } else {
                int shift = step0;
                if ((j & 1) && shift > 0) shift -= 1;

                const int len = n - shift;
                if (len > 0) {
                    int i = 0;
                    while (i < len) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)(len - i));
                        vuint32m1_t vc = __riscv_vle32_v_u32m1((const uint32_t *)(curr + i), vl);
                        vuint32m1_t vp = __riscv_vle32_v_u32m1((const uint32_t *)(prev + i + shift), vl);
                        vuint32m1_t vs = __riscv_vadd_vv_u32m1(vc, vp, vl);
                        vs = __riscv_vminu_vx_u32m1(vs, 0x7fffffffU, vl);
                        __riscv_vse32_v_u32m1((uint32_t *)(curr + i), vs, vl);
                        i += (int)vl;
                    }
                }
            }
        }

        int *tmp = prev;
        prev = curr;
        curr = tmp;
    }

    return prev[0];
}
