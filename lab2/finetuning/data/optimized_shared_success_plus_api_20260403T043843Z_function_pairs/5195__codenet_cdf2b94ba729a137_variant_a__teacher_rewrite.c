/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5195
 * Dataset record id: teacher::codenet_cdf2b94ba729a137_variant_a::grounded_direct_v1
 * sample_id: codenet_cdf2b94ba729a137_variant_a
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
int compute_stride_divisor_signature(int limit, unsigned char *is_composite, int *score, int stride, long long *reduced_sum) {
    if (limit < 0 || is_composite == 0 || score == 0) {
        if (reduced_sum != 0) {
            *reduced_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i <= limit; ++i) {
        is_composite[i] = 0;
        score[i] = 0;
    }
    is_composite[0] = 1;
    if (limit >= 1) {
        is_composite[1] = 1;
    }

    int prime_count = 0;
    for (int p = 2; p <= limit; ++p) {
        if (is_composite[p] == 0) {
            ++prime_count;
            for (int k = p; k <= limit; k += p) {
                int *cell = score + k;
                int q = k / p;
                if ((q & 1) == 0) {
                    *cell -= p;
                } else {
                    *cell += p;
                }
                if (k != p) {
                    is_composite[k] = 1;
                }
            }
        }
    }

    if (stride < 1) {
        stride = 1;
    }

    long long acc = 0;
    for (int i = 0; i <= limit; i += stride) {
        int v = score[i];
        if (v < 0) {
            v = -v;
        }
        if ((i & 1) == 0) {
            acc += (long long)v;
        } else {
            acc -= (long long)(v / 2);
        }
    }

    if (reduced_sum != 0) {
        *reduced_sum = acc;
    }
    return prime_count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int compute_stride_divisor_signature(int limit, unsigned char *is_composite, int *score, int stride, long long *reduced_sum)
{
    if (limit < 0 || is_composite == 0 || score == 0) {
        if (reduced_sum != 0) {
            *reduced_sum = 0;
        }
        return 0;
    }

    for (int i = 0; i <= limit; ++i) {
        is_composite[i] = 0;
        score[i] = 0;
    }
    is_composite[0] = 1;
    if (limit >= 1) {
        is_composite[1] = 1;
    }

    int prime_count = 0;
    for (int p = 2; p <= limit; ++p) {
        if (is_composite[p] == 0) {
            ++prime_count;
            for (int k = p; k <= limit; k += p) {
                int *cell = score + k;
                int q = k / p;
                if ((q & 1) == 0) {
                    *cell -= p;
                } else {
                    *cell += p;
                }
                if (k != p) {
                    is_composite[k] = 1;
                }
            }
        }
    }

    if (stride < 1) {
        stride = 1;
    }

    size_t count = (size_t)(limit / stride) + 1u;
    ptrdiff_t score_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);

    size_t vl_acc = __riscv_vsetvl_e32m1(count);
    vint32m1_t vzero32 = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint64m2_t vacc = __riscv_vwadd_vx_i64m2(vzero32, 0, vl_acc);

    const int stride_even = ((stride & 1) == 0);
    size_t k = 0;
    while (k < count) {
        size_t vl = __riscv_vsetvl_e32m1(count - k);
        const int32_t *sp = (const int32_t *)(score + (ptrdiff_t)k * stride);

        vint32m1_t vs = __riscv_vlse32_v_i32m1(sp, score_stride, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vs, vl);
        vint32m1_t vabs = __riscv_vmax_vv_i32m1(vs, vneg, vl);

        vint32m1_t term = vabs;
        if (!stride_even) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vk = __riscv_vadd_vx_u32m1(vid, (uint32_t)k, vl);
            vuint32m1_t vlsb = __riscv_vand_vx_u32m1(vk, 1u, vl);
            vbool32_t modd = __riscv_vmsne_vx_u32m1_b32(vlsb, 0u, vl);

            vint32m1_t vhalf = __riscv_vsra_vx_i32m1(vabs, 1, vl);
            vint32m1_t vodd = __riscv_vneg_v_i32m1(vhalf, vl);
            term = __riscv_vmerge_vvm_i32m1(vabs, vodd, modd, vl);
        }

        vacc = __riscv_vwadd_wv_i64m2(vacc, term, vl);
        k += vl;
    }

    size_t vl_red = __riscv_vsetvl_e64m2(vl_acc);
    vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, vl_red);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vl_red);
    int64_t acc64 = 0;
    __riscv_vse64_v_i64m1(&acc64, vred, 1);
    long long acc = (long long)acc64;

    if (reduced_sum != 0) {
        *reduced_sum = acc;
    }
    return prime_count;
}
