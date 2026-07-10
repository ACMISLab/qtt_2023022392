/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 7294
 * Dataset record id: teacher::codenet_9f12d94a9543e520_variant_a::grounded_direct_v1
 * sample_id: codenet_9f12d94a9543e520_variant_a
 * split: test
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
int count_stride_quad_sums(const int *values, int n, int stride, int target) {
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int matches = 0;
    for (int base = 0; base < stride && base < n; ++base) {
        int lane[10];
        int lane_len = 0;

        for (int idx = base; idx < n && lane_len < 10; idx += stride) {
            *(lane + lane_len) = *(values + idx);
            ++lane_len;
        }

        if (lane_len < 4) {
            continue;
        }

        int upper = 1 << lane_len;
        for (int mask = 0; mask < upper; ++mask) {
            int picked = 0;
            int sum = 0;

            for (int bit = 0; bit < lane_len; ++bit) {
                if ((mask & (1 << bit)) != 0) {
                    sum += *(lane + bit);
                    ++picked;
                    if (picked > 4) {
                        break;
                    }
                }
            }

            if (picked == 4 && sum == target) {
                ++matches;
            }
        }
    }

    return matches;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_stride_quad_sums(const int *values, int n, int stride, int target)
{
    if (values == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    int matches = 0;
    int base_limit = stride < n ? stride : n;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    for (int base = 0; base < base_limit; ++base) {
        int lane[10];
        int lane_len = ((n - base) + stride - 1) / stride;
        if (lane_len > 10) {
            lane_len = 10;
        }

        for (int i = 0; i < lane_len;) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(lane_len - i));
            vint32m1_t vs =
                __riscv_vlse32_v_i32m1(values + base + i * stride, byte_stride, vl);
            __riscv_vse32_v_i32m1(lane + i, vs, vl);
            i += (int)vl;
        }

        if (lane_len < 4) {
            continue;
        }

        for (int a = 0; a < lane_len - 3; ++a) {
            int va = lane[a];
            for (int b = a + 1; b < lane_len - 2; ++b) {
                int vab = va + lane[b];
                for (int c = b + 1; c < lane_len - 1; ++c) {
                    int rem = target - (vab + lane[c]);
                    int tail = lane_len - (c + 1);
                    if (tail <= 0) {
                        continue;
                    }

                    const int *ptr = lane + c + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)tail);
                    vint32m1_t vd = __riscv_vle32_v_i32m1(ptr, vl);
                    vbool32_t m = __riscv_vmseq_vx_i32m1_b32(vd, rem, vl);
                    matches += (int)__riscv_vcpop_m_b32(m, vl);
                }
            }
        }
    }

    return matches;
}
