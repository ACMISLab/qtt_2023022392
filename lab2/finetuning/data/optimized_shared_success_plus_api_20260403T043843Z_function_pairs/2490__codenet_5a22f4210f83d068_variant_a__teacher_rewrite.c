/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2490
 * Dataset record id: teacher::codenet_5a22f4210f83d068_variant_a::grounded_direct_v1
 * sample_id: codenet_5a22f4210f83d068_variant_a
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
int reduce_stride_with_priority(const int *data, const int *rank, int length, int stride, int *tmp_data, int *tmp_rank) {
    if (data == 0 || rank == 0 || tmp_data == 0 || tmp_rank == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int top = -1;
    int idx = 0;
    while (idx < length) {
        int p = *(rank + idx);
        int v = *(data + idx);

        while (top >= 0 && p <= tmp_rank[top]) {
            int prev_v = tmp_data[top];
            int prev_p = tmp_rank[top];
            top--;

            if (prev_p - p <= 1) {
                v += prev_v;
            } else {
                v -= prev_v / 2;
            }

            if (v < 0) {
                v = -v + p;
            }
        }

        if (top >= 0 && ((tmp_data[top] ^ v) & 1) == 0) {
            tmp_data[top] += v;
            if (p < tmp_rank[top]) {
                tmp_rank[top] = p;
            }
        } else {
            top++;
            tmp_data[top] = v;
            tmp_rank[top] = p;
        }

        idx += stride;
    }

    int total = 0;
    while (top >= 0) {
        if (tmp_rank[top] & 1) {
            total -= tmp_data[top];
        } else {
            total += tmp_data[top];
        }
        top--;
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reduce_stride_with_priority(const int *data, const int *rank, int length, int stride, int *tmp_data, int *tmp_rank)
{
    if (data == 0 || rank == 0 || tmp_data == 0 || tmp_rank == 0 || length <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }

    int top = -1;
    int count = (length - 1) / stride + 1;

    for (int i = 0; i < count; ++i) {
        int p = rank[i * stride];
        int v = data[i * stride];

        while (top >= 0 && p <= tmp_rank[top]) {
            int prev_v = tmp_data[top];
            int prev_p = tmp_rank[top];
            top--;

            if (prev_p - p <= 1) {
                v += prev_v;
            } else {
                v -= prev_v / 2;
            }

            if (v < 0) {
                v = -v + p;
            }
        }

        if (top >= 0 && ((tmp_data[top] ^ v) & 1) == 0) {
            tmp_data[top] += v;
            if (p < tmp_rank[top]) {
                tmp_rank[top] = p;
            }
        } else {
            top++;
            tmp_data[top] = v;
            tmp_rank[top] = p;
        }
    }

    int total = 0;
    int n = top + 1;
    if (n > 0) {
        const int *rptr = tmp_rank;
        const int *dptr = tmp_data;
        size_t remaining = (size_t)n;

        size_t vlmax = __riscv_vsetvl_e32m1(remaining);
        vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vlmax);
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1(remaining);
            vint32m1_t vr = __riscv_vle32_v_i32m1(rptr, vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1(dptr, vl);

            vbool32_t modd =
                __riscv_vmsne_vx_i32m1_b32(__riscv_vand_vx_i32m1(vr, 1, vl), 0, vl);
            vint32m1_t vneg = __riscv_vneg_v_i32m1(vd, vl);
            vint32m1_t vsigned = __riscv_vmerge_vvm_i32m1(vd, vneg, modd, vl);

            vacc = __riscv_vadd_vv_i32m1(vacc, vsigned, vl);
            rptr += vl;
            dptr += vl;
            remaining -= vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vacc, vzero, vlmax);
        total = __riscv_vmv_x_s_i32m1_i32(vred);
    }

    return total;
}
