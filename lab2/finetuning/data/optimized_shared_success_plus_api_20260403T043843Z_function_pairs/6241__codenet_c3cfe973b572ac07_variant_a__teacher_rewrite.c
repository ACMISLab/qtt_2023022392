/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6241
 * Dataset record id: teacher::codenet_c3cfe973b572ac07_variant_a::whitelist_strict_v1
 * sample_id: codenet_c3cfe973b572ac07_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
long long interleave_stride_reduce(const int *a, int n_a,
                                   const int *b, int n_b,
                                   int step_a, int step_b,
                                   int *out, int out_cap)
{
    int ia = 0;
    int ib = 0;
    int k = 0;
    long long sum = 0;

    if (out == 0 || step_a <= 0 || step_b <= 0 || out_cap <= 0) {
        return 0;
    }
    if (n_a > 0 && a == 0) {
        return 0;
    }
    if (n_b > 0 && b == 0) {
        return 0;
    }

    while (ia < n_a && ib < n_b && k < out_cap) {
        int next_a = ia + step_a;

        *(out + k) = *(a + ia);
        sum += (long long)*(out + k);
        k++;

        if (next_a < n_a && k < out_cap) {
            int next_b = ib + step_b;
            int left = *(a + next_a - step_a);
            int right = *(b + ib);

            if (right > left) {
                *(out + k) = right - left;
            } else {
                *(out + k) = left + right;
            }

            if ((*(out + k) & 1) != 0) {
                *(out + k) += 1;
            }

            sum += (long long)*(out + k);
            k++;
            ib = next_b;
        }

        ia = next_a;
    }

    while (ia < n_a && k < out_cap) {
        int v = *(a + ia);
        if (v < 0) {
            v = -v;
        }
        *(out + k) = v;
        sum += (long long)v;
        ia += step_a;
        k++;
    }

    while (ib < n_b && k < out_cap) {
        int v = *(b + ib);
        if ((k & 1) != 0) {
            v = -v;
        }
        *(out + k) = v;
        sum += (long long)v;
        ib += step_b;
        k++;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long interleave_stride_reduce(const int *a, int n_a,
                                  const int *b, int n_b,
                                  int step_a, int step_b,
                                  int *out, int out_cap)
{
    int ia = 0;
    int ib = 0;
    int k = 0;
    long long sum = 0;

    if (out == 0 || step_a <= 0 || step_b <= 0 || out_cap <= 0) {
        return 0;
    }
    if (n_a > 0 && a == 0) {
        return 0;
    }
    if (n_b > 0 && b == 0) {
        return 0;
    }

    while (ia < n_a && ib < n_b && k < out_cap) {
        int next_a = ia + step_a;

        out[k] = a[ia];
        sum += (long long)out[k];
        k++;

        if (next_a < n_a && k < out_cap) {
            int next_b = ib + step_b;
            int left = a[next_a - step_a];
            int right = b[ib];

            if (right > left) {
                out[k] = right - left;
            } else {
                out[k] = left + right;
            }

            if ((out[k] & 1) != 0) {
                out[k] += 1;
            }

            sum += (long long)out[k];
            k++;
            ib = next_b;
        }

        ia = next_a;
    }

    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);

    if (ia < n_a && k < out_cap) {
        vint64m2_t sumv = __riscv_vmv_v_x_i64m2(0, vlmax);
        const ptrdiff_t stride_a = (ptrdiff_t)step_a * (ptrdiff_t)sizeof(int32_t);

        while (ia < n_a && k < out_cap) {
            long long rem_a = (long long)n_a - (long long)ia;
            long long iters_a = (rem_a + (long long)step_a - 1LL) / (long long)step_a;
            long long out_room = (long long)out_cap - (long long)k;
            long long iters = iters_a < out_room ? iters_a : out_room;
            if (iters <= 0) break;

            if ((size_t)iters >= vlmax) {
                vint32m1_t v = (step_a == 1)
                                   ? __riscv_vle32_v_i32m1((const int32_t *)(a + ia), vlmax)
                                   : __riscv_vlse32_v_i32m1((const int32_t *)(a + ia), stride_a, vlmax);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vlmax);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vlmax);

                __riscv_vse32_v_i32m1((int32_t *)(out + k), vabs, vlmax);
                sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vwadd_vx_i64m2(vabs, 0, vlmax), vlmax);

                ia += (int)(step_a * (int)vlmax);
                k += (int)vlmax;
            } else {
                size_t chunk = (size_t)iters;
                vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

                vint32m1_t v = (step_a == 1) ? __riscv_vle32_v_i32m1_m(in_range, (const int32_t *)(a + ia), vlmax)
                                             : __riscv_vlse32_v_i32m1_m(in_range, (const int32_t *)(a + ia), stride_a, vlmax);
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(v, 0, vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vlmax);
                vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(v, vneg, mneg, vlmax);

                __riscv_vse32_v_i32m1_m(in_range, (int32_t *)(out + k), vabs, vlmax);
                sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vwadd_vx_i64m2(vabs, 0, vlmax), vlmax);

                ia += (int)(step_a * (int)chunk);
                k += (int)chunk;
            }
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(sumv, vzero, vlmax);
        sum += __riscv_vmv_x_s_i64m1_i64(red);
    }

    if (ib < n_b && k < out_cap) {
        vint64m2_t sumv = __riscv_vmv_v_x_i64m2(0, vlmax);
        const ptrdiff_t stride_b = (ptrdiff_t)step_b * (ptrdiff_t)sizeof(int32_t);
        const unsigned base_parity = (unsigned)k & 1u;
        vuint32m1_t idx = __riscv_vadd_vx_u32m1(vid, base_parity, vlmax);
        vuint32m1_t idx1 = __riscv_vand_vx_u32m1(idx, 1u, vlmax);
        vbool32_t mod_odd = __riscv_vmsne_vx_u32m1_b32(idx1, 0u, vlmax);

        while (ib < n_b && k < out_cap) {
            long long rem_b = (long long)n_b - (long long)ib;
            long long iters_b = (rem_b + (long long)step_b - 1LL) / (long long)step_b;
            long long out_room = (long long)out_cap - (long long)k;
            long long iters = iters_b < out_room ? iters_b : out_room;
            if (iters <= 0) break;

            if ((size_t)iters >= vlmax) {
                vint32m1_t v = (step_b == 1)
                                   ? __riscv_vle32_v_i32m1((const int32_t *)(b + ib), vlmax)
                                   : __riscv_vlse32_v_i32m1((const int32_t *)(b + ib), stride_b, vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vlmax);
                vint32m1_t vs = __riscv_vmerge_vvm_i32m1(v, vneg, mod_odd, vlmax);

                __riscv_vse32_v_i32m1((int32_t *)(out + k), vs, vlmax);
                sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vwadd_vx_i64m2(vs, 0, vlmax), vlmax);

                ib += (int)(step_b * (int)vlmax);
                k += (int)vlmax;
            } else {
                size_t chunk = (size_t)iters;
                vbool32_t in_range = __riscv_vmsltu_vx_u32m1_b32(vid, chunk, vlmax);

                vint32m1_t v = (step_b == 1) ? __riscv_vle32_v_i32m1_m(in_range, (const int32_t *)(b + ib), vlmax)
                                             : __riscv_vlse32_v_i32m1_m(in_range, (const int32_t *)(b + ib), stride_b, vlmax);
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
                vint32m1_t vneg = __riscv_vsub_vv_i32m1(vzero, v, vlmax);
                vint32m1_t vs = __riscv_vmerge_vvm_i32m1(v, vneg, mod_odd, vlmax);

                __riscv_vse32_v_i32m1_m(in_range, (int32_t *)(out + k), vs, vlmax);
                sumv = __riscv_vadd_vv_i64m2(sumv, __riscv_vwadd_vx_i64m2(vs, 0, vlmax), vlmax);

                ib += (int)(step_b * (int)chunk);
                k += (int)chunk;
            }
        }

        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t red = __riscv_vredsum_vs_i64m2_i64m1(sumv, vzero, vlmax);
        sum += __riscv_vmv_x_s_i64m1_i64(red);
    }

    return sum;
}
