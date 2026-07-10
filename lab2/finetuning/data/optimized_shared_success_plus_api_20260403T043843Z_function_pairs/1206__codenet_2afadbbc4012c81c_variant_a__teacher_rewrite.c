/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1206
 * Dataset record id: teacher::codenet_2afadbbc4012c81c_variant_a::grounded_direct_v1
 * sample_id: codenet_2afadbbc4012c81c_variant_a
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
long long reorder_stride_checksum(int *ans, int len, const int *a_idx, const int *b_idx, int pair_count, int stride, int rounds) {
    if (ans == 0 || a_idx == 0 || b_idx == 0 || len <= 0 || pair_count < 0 || stride <= 0 || rounds <= 0) {
        return 0;
    }

    for (int i = 0; i < len; ++i) {
        ans[i] = (i * 5 + 3) % (len + 7);
    }

    for (int i = 0; i < pair_count; ++i) {
        int li = a_idx[i] % len;
        int ri = b_idx[i] % len;
        if (li < 0) li += len;
        if (ri < 0) ri += len;

        int *pl = ans + li;
        int *pr = ans + ri;
        int t = *pl;
        *pl = *pr;
        *pr = t;

        if (((*pl + *pr + i) & 1) == 0) {
            *pl += (i % 3);
        } else {
            *pr -= (i % 2);
        }
    }

    long long total = 0;
    for (int r = 1; r <= rounds; ++r) {
        long long round_sum = 0;
        int start = r % stride;
        for (int j = start; j < len; j += stride) {
            int v = ans[j];
            if (v < r) {
                ans[j] = v + r;
            } else if (((j + r) & 1) == 0) {
                ans[j] = v - (r / 2);
            } else {
                ans[j] = v + (r % 4);
            }
            round_sum += ans[j];
        }
        if (round_sum < 0) round_sum = -round_sum;
        total += round_sum;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reorder_stride_checksum(int *ans, int len, const int *a_idx, const int *b_idx, int pair_count, int stride, int rounds)
{
    if (ans == 0 || a_idx == 0 || b_idx == 0 || len <= 0 || pair_count < 0 || stride <= 0 || rounds <= 0) {
        return 0;
    }

    for (int i = 0; i < len; ++i) {
        ans[i] = (i * 5 + 3) % (len + 7);
    }

    for (int i = 0; i < pair_count; ++i) {
        int li = a_idx[i] % len;
        int ri = b_idx[i] % len;
        if (li < 0) li += len;
        if (ri < 0) ri += len;

        int *pl = ans + li;
        int *pr = ans + ri;
        int t = *pl;
        *pl = *pr;
        *pr = t;

        if (((*pl + *pr + i) & 1) == 0) {
            *pl += (i % 3);
        } else {
            *pr -= (i % 2);
        }
    }

    long long total = 0;

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    int step = (int)vlmax;
    vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    vuint32m1_t vid_lsb = __riscv_vand_vx_u32m1(vid, 1u, vlmax);

    for (int r = 1; r <= rounds; ++r) {
        long long round_sum = 0;
        int start = r % stride;

        if (start < len && step > 0) {
            int count = ((len - 1 - start) / stride) + 1;
            int processed = 0;

            const int r_half = r / 2;
            const int r_mod4 = r & 3;

            vint64m2_t vsum = __riscv_vmv_v_x_i64m2(0, vlmax);

            if ((stride & 1) == 0) {
                const int use_even = (((start + r) & 1) == 0);
                for (; processed + step <= count; processed += step) {
                    int base_j = start + processed * stride;
                    int32_t *base_ptr = (int32_t *)(ans + base_j);

                    vint32m1_t v = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vlmax);
                    vbool32_t mask_lt = __riscv_vmslt_vx_i32m1_b32(v, r, vlmax);
                    vint32m1_t v_add = __riscv_vadd_vx_i32m1(v, r, vlmax);

                    vint32m1_t v_else = use_even ? __riscv_vsub_vx_i32m1(v, r_half, vlmax)
                                                 : __riscv_vadd_vx_i32m1(v, r_mod4, vlmax);
                    vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(v_else, v_add, mask_lt, vlmax);

                    __riscv_vsse32_v_i32m1(base_ptr, byte_stride, vnew, vlmax);

                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vnew, 0, vlmax);
                    vsum = __riscv_vadd_vv_i64m2(vsum, v64, vlmax);
                }
            } else {
                const uint32_t r_parity = (uint32_t)r & 1u;
                for (; processed + step <= count; processed += step) {
                    int base_j = start + processed * stride;
                    int32_t *base_ptr = (int32_t *)(ans + base_j);

                    vint32m1_t v = __riscv_vlse32_v_i32m1(base_ptr, byte_stride, vlmax);
                    vbool32_t mask_lt = __riscv_vmslt_vx_i32m1_b32(v, r, vlmax);
                    vint32m1_t v_add = __riscv_vadd_vx_i32m1(v, r, vlmax);

                    vint32m1_t v_even = __riscv_vsub_vx_i32m1(v, r_half, vlmax);
                    vint32m1_t v_odd = __riscv_vadd_vx_i32m1(v, r_mod4, vlmax);

                    uint32_t base_parity = ((uint32_t)base_j & 1u) ^ r_parity;
                    vuint32m1_t vpar = __riscv_vxor_vx_u32m1(vid_lsb, base_parity, vlmax);
                    vbool32_t mask_even = __riscv_vmseq_vx_u32m1_b32(vpar, 0u, vlmax);

                    vint32m1_t v_else = __riscv_vmerge_vvm_i32m1(v_odd, v_even, mask_even, vlmax);
                    vint32m1_t vnew = __riscv_vmerge_vvm_i32m1(v_else, v_add, mask_lt, vlmax);

                    __riscv_vsse32_v_i32m1(base_ptr, byte_stride, vnew, vlmax);

                    vint64m2_t v64 = __riscv_vwadd_vx_i64m2(vnew, 0, vlmax);
                    vsum = __riscv_vadd_vv_i64m2(vsum, v64, vlmax);
                }
            }

            vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
            vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vsum, vzero, vlmax);
            int64_t partial = 0;
            __riscv_vse64_v_i64m1(&partial, vred, 1);
            round_sum += (long long)partial;

            for (int j = start + processed * stride; processed < count; ++processed, j += stride) {
                int v = ans[j];
                if (v < r) {
                    ans[j] = v + r;
                } else if (((j + r) & 1) == 0) {
                    ans[j] = v - r_half;
                } else {
                    ans[j] = v + r_mod4;
                }
                round_sum += ans[j];
            }
        } else if (start < len) {
            int r_half = r / 2;
            int r_mod4 = r & 3;
            for (int j = start; j < len; j += stride) {
                int v = ans[j];
                if (v < r) {
                    ans[j] = v + r;
                } else if (((j + r) & 1) == 0) {
                    ans[j] = v - r_half;
                } else {
                    ans[j] = v + r_mod4;
                }
                round_sum += ans[j];
            }
        }

        if (round_sum < 0) {
            round_sum = -round_sum;
        }
        total += round_sum;
    }

    return total;
}
