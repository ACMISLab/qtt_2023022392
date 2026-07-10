/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0330
 * Dataset record id: teacher::codenet_02b5c397642ce2ee_variant_a::grounded_direct_v1
 * sample_id: codenet_02b5c397642ce2ee_variant_a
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
int count_digit_paths_stride(const int *digits, int digits_len, int target, int rounds, int stride) {
    if (target < 0 || rounds < 0 || stride <= 0) {
        return 0;
    }
    if (rounds == 0) {
        return target == 0 ? 1 : 0;
    }
    if (digits == 0 || digits_len <= 0) {
        return 0;
    }

    int prev[target + 1];
    int curr[target + 1];

    for (int s = 0; s <= target; ++s) {
        prev[s] = 0;
    }
    prev[0] = 1;

    for (int step = 0; step < rounds; ++step) {
        for (int s = 0; s <= target; ++s) {
            curr[s] = 0;
        }

        int base = step % stride;
        for (int idx = base; idx < digits_len; idx += stride) {
            int d = *(digits + idx);
            if (d < 0 || d > target) {
                continue;
            }

            for (int s = d; s <= target; ++s) {
                int add = prev[s - d];
                if (add == 0) {
                    continue;
                }
                if (curr[s] > 2147483647 - add) {
                    curr[s] = 2147483647;
                } else {
                    curr[s] += add;
                }
            }
        }

        for (int s = 0; s <= target; ++s) {
            prev[s] = curr[s];
        }
    }

    return prev[target];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_digit_paths_stride(const int *digits, int digits_len, int target, int rounds, int stride)
{
    if (target < 0 || rounds < 0 || stride <= 0) {
        return 0;
    }
    if (rounds == 0) {
        return target == 0 ? 1 : 0;
    }
    if (digits == 0 || digits_len <= 0) {
        return 0;
    }

    int prev[target + 1];
    int curr[target + 1];

    for (int s = 0; s <= target;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(target + 1 - s));
        __riscv_vse32_v_i32m1(prev + s, __riscv_vmv_v_x_i32m1(0, vl), vl);
        s += (int)vl;
    }
    prev[0] = 1;

    for (int step = 0; step < rounds; ++step) {
        for (int s = 0; s <= target;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target + 1 - s));
            __riscv_vse32_v_i32m1(curr + s, __riscv_vmv_v_x_i32m1(0, vl), vl);
            s += (int)vl;
        }

        int base = step % stride;
        for (int idx = base; idx < digits_len; idx += stride) {
            int d = digits[idx];
            if ((unsigned)d > (unsigned)target) {
                continue;
            }

            int span = target - d + 1;
            for (int off = 0; off < span;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(span - off));
                vint32m1_t vprev = __riscv_vle32_v_i32m1(prev + off, vl);
                vint32m1_t vcurr = __riscv_vle32_v_i32m1(curr + d + off, vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vcurr, vprev, vl);
                vint32m1_t vmax = __riscv_vmv_v_x_i32m1(2147483647, vl);
                vmax = __riscv_vsub_vv_i32m1(vmax, vcurr, vl);
                vbool32_t mover = __riscv_vmsgt_vv_i32m1_b32(vprev, vmax, vl);
                vint32m1_t vout = __riscv_vmerge_vxm_i32m1(vsum, 2147483647, mover, vl);
                __riscv_vse32_v_i32m1(curr + d + off, vout, vl);

                off += (int)vl;
            }
        }

        for (int s = 0; s <= target;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(target + 1 - s));
            __riscv_vse32_v_i32m1(prev + s, __riscv_vle32_v_i32m1(curr + s, vl), vl);
            s += (int)vl;
        }
    }

    return prev[target];
}
