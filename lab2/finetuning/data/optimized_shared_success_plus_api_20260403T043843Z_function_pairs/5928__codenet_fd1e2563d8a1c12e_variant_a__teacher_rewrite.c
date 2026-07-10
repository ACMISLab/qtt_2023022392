/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5928
 * Dataset record id: teacher::codenet_fd1e2563d8a1c12e_variant_a::grounded_direct_v1
 * sample_id: codenet_fd1e2563d8a1c12e_variant_a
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
int evaluate_masked_stride_sequence(const int *a, int n, unsigned int mask, int stride, int *sum_out)
{
    int i;
    int last = 0;
    int sum = 0;
    int initialized = 0;

    for (i = 0; i < n; ++i) {
        int v = a[i * stride];
        unsigned int bit = (mask >> (i & 31)) & 1u;

        if (bit != 0u) {
            sum += (v > 0) ? 1 : 0;
            continue;
        }

        if (!initialized || v > last) {
            last = v;
            sum += v;
            initialized = 1;
        } else {
            sum -= (n - i);
            break;
        }
    }

    if (sum_out != 0) {
        *sum_out = sum;
    }

    return (i == n && initialized) ? 1 : 0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_masked_stride_sequence(const int *a, int n, unsigned int mask, int stride, int *sum_out)
{
    int i = 0;
    int last = 0;
    int sum = 0;
    int initialized = 0;

    const ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    while (i < n) {
        unsigned int bit = (mask >> (i & 31)) & 1u;

        if (bit != 0u) {
            int mod = i & 31;
            uint32_t rot = (uint32_t)((mask >> mod) | (mask << ((32 - mod) & 31)));
            uint32_t inv = ~rot;
            int run = inv ? __builtin_ctz(inv) : 32;

            int remaining_n = n - i;
            if (run > remaining_n) {
                run = remaining_n;
            }

            int processed = 0;
            while (processed < run) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run - processed));
                const int32_t *base =
                    (const int32_t *)(a + (ptrdiff_t)(i + processed) * (ptrdiff_t)stride);
                vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
                vbool32_t mpos = __riscv_vmsgt_vx_i32m1_b32(vv, 0, vl);
                sum += (int)__riscv_vcpop_m_b32(mpos, vl);
                processed += (int)vl;
            }

            i += run;
            continue;
        }

        int v = a[(ptrdiff_t)i * (ptrdiff_t)stride];
        if (!initialized || v > last) {
            last = v;
            sum += v;
            initialized = 1;
            ++i;
            continue;
        }

        sum -= (n - i);
        break;
    }

    if (sum_out != 0) {
        *sum_out = sum;
    }

    return (i == n && initialized) ? 1 : 0;
}
