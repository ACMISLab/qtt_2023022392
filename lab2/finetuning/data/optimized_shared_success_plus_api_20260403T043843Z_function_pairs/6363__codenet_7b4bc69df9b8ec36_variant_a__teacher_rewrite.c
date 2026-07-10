/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6363
 * Dataset record id: teacher::codenet_7b4bc69df9b8ec36_variant_a::skeleton_first_v1
 * sample_id: codenet_7b4bc69df9b8ec36_variant_a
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
int fuse_overflow_bins_strided(const int *a, int n_a, int stride_a,
                               const int *b, int n_b, int stride_b,
                               int bin_cap, int *out, int out_cap)
{
    int i = 0;
    int out_len = 0;
    int spill = 0;

    if (!a || !b || !out || n_a < 0 || n_b < 0 || stride_a <= 0 || stride_b <= 0 || bin_cap <= 0 || out_cap <= 0) {
        return -1;
    }

    while ((i < n_a || i < n_b || spill != 0) && out_len < out_cap) {
        int va = 0;
        int vb = 0;
        int total;

        if (i < n_a) {
            va = *(a + i * stride_a);
            if (va < 0) {
                va = 0;
            }
        }

        if (i < n_b) {
            vb = *(b + i * stride_b);
            if (vb < 0) {
                vb = 0;
            }
        }

        total = va + vb + spill;

        if (total > bin_cap) {
            out[out_len] = bin_cap;
            spill = total - bin_cap;
        } else {
            out[out_len] = total;
            spill = 0;
        }

        if ((out_len & 1) && spill > 0 && out[out_len] > 0) {
            out[out_len] -= 1;
            spill += 1;
        }

        out_len++;
        i++;
    }

    if (i < n_a || i < n_b || spill != 0) {
        return -2;
    }

    return out_len;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int fuse_overflow_bins_strided(const int *a, int n_a, int stride_a, const int *b, int n_b, int stride_b, int bin_cap, int *out, int out_cap)
{
    int i = 0;
    int out_len = 0;
    int spill = 0;

    if (!a || !b || !out || n_a < 0 || n_b < 0 || stride_a <= 0 || stride_b <= 0 || bin_cap <= 0 || out_cap <= 0) {
        return -1;
    }

    ptrdiff_t byte_stride_a = (ptrdiff_t)stride_a * (ptrdiff_t)sizeof(int);
    ptrdiff_t byte_stride_b = (ptrdiff_t)stride_b * (ptrdiff_t)sizeof(int);

    while ((i < n_a || i < n_b || spill != 0) && out_len < out_cap) {
        if (spill == 0) {
            int remain_out = out_cap - out_len;
            int remain_a = n_a - i;
            int remain_b = n_b - i;

            if (remain_out > 0) {
                if (remain_a > 0 && remain_b > 0) {
                    int step = remain_a < remain_b ? remain_a : remain_b;
                    if (step > remain_out) step = remain_out;

                    size_t vl = __riscv_vsetvl_e32m1((size_t)step);
                    vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)(a + (ptrdiff_t)i * (ptrdiff_t)stride_a), byte_stride_a, vl);
                    vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)(b + (ptrdiff_t)i * (ptrdiff_t)stride_b), byte_stride_b, vl);

                    va = __riscv_vmax_vx_i32m1(va, 0, vl);
                    vb = __riscv_vmax_vx_i32m1(vb, 0, vl);

                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(va, vb, vl);
                    vbool32_t over = __riscv_vmsgt_vx_i32m1_b32(vsum, bin_cap, vl);
                    if (__riscv_vcpop_m_b32(over, vl) == 0) {
                        __riscv_vse32_v_i32m1((int32_t *)(out + out_len), vsum, vl);
                        i += (int)vl;
                        out_len += (int)vl;
                        continue;
                    }
                } else if (remain_a > 0) {
                    int step = remain_a;
                    if (step > remain_out) step = remain_out;

                    size_t vl = __riscv_vsetvl_e32m1((size_t)step);
                    vint32m1_t va = __riscv_vlse32_v_i32m1((const int32_t *)(a + (ptrdiff_t)i * (ptrdiff_t)stride_a), byte_stride_a, vl);
                    va = __riscv_vmax_vx_i32m1(va, 0, vl);

                    vbool32_t over = __riscv_vmsgt_vx_i32m1_b32(va, bin_cap, vl);
                    if (__riscv_vcpop_m_b32(over, vl) == 0) {
                        __riscv_vse32_v_i32m1((int32_t *)(out + out_len), va, vl);
                        i += (int)vl;
                        out_len += (int)vl;
                        continue;
                    }
                } else if (remain_b > 0) {
                    int step = remain_b;
                    if (step > remain_out) step = remain_out;

                    size_t vl = __riscv_vsetvl_e32m1((size_t)step);
                    vint32m1_t vb = __riscv_vlse32_v_i32m1((const int32_t *)(b + (ptrdiff_t)i * (ptrdiff_t)stride_b), byte_stride_b, vl);
                    vb = __riscv_vmax_vx_i32m1(vb, 0, vl);

                    vbool32_t over = __riscv_vmsgt_vx_i32m1_b32(vb, bin_cap, vl);
                    if (__riscv_vcpop_m_b32(over, vl) == 0) {
                        __riscv_vse32_v_i32m1((int32_t *)(out + out_len), vb, vl);
                        i += (int)vl;
                        out_len += (int)vl;
                        continue;
                    }
                }
            }
        }

        int va = 0;
        int vb = 0;
        int total;
        int cur_out;

        if (i < n_a) {
            va = *(a + (ptrdiff_t)i * (ptrdiff_t)stride_a);
            if (va < 0) {
                va = 0;
            }
        }

        if (i < n_b) {
            vb = *(b + (ptrdiff_t)i * (ptrdiff_t)stride_b);
            if (vb < 0) {
                vb = 0;
            }
        }

        total = va + vb + spill;

        if (total > bin_cap) {
            cur_out = bin_cap;
            spill = total - bin_cap;
        } else {
            cur_out = total;
            spill = 0;
        }

        if ((out_len & 1) && spill > 0 && cur_out > 0) {
            cur_out -= 1;
            spill += 1;
        }

        out[out_len] = cur_out;
        out_len++;
        i++;
    }

    if (i < n_a || i < n_b || spill != 0) {
        return -2;
    }

    return out_len;
}
