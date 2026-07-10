/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0501
 * Dataset record id: teacher::codenet_0eabde93028503cc_variant_a::grounded_direct_v1
 * sample_id: codenet_0eabde93028503cc_variant_a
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
int merge_stride_select_sum(const int *a, int n, const int *b, int m, int *out, int out_capacity, int out_stride, int gate)
{
    if (!a || !b || !out || n < 0 || m < 0 || out_capacity <= 0 || out_stride <= 0) {
        return 0;
    }

    int i = 0;
    int j = 0;
    int written = 0;
    int sum = 0;
    int threshold = gate;

    while (i < n && j < m) {
        int out_index = written * out_stride;
        if (out_index >= out_capacity) {
            break;
        }

        int va = *(a + i);
        int vb = *(b + j);
        int pick;

        if (va <= vb) {
            pick = va;
            i += 1;
        } else {
            pick = vb;
            j += 1;
        }

        if (pick >= threshold || (written & 1)) {
            out[out_index] = pick;
            sum += pick;
            written += 1;
            threshold = (threshold + pick) / 2;
        } else {
            threshold -= (threshold - pick) / 3;
        }
    }

    while (i < n) {
        int out_index = written * out_stride;
        if (out_index >= out_capacity) {
            break;
        }

        int v = *(a + i);
        if (v >= threshold) {
            out[out_index] = v;
            sum += v;
            written += 1;
        }
        i += 2;
    }

    while (j < m) {
        int out_index = written * out_stride;
        if (out_index >= out_capacity) {
            break;
        }

        int v = *(b + j);
        if (v >= threshold) {
            out[out_index] = v;
            sum += v;
            written += 1;
        }
        j += 2;
    }

    return sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int merge_stride_select_sum(const int *a, int n, const int *b, int m, int *out, int out_capacity, int out_stride, int gate)
{
    if (!a || !b || !out || n < 0 || m < 0 || out_capacity <= 0 || out_stride <= 0) {
        return 0;
    }

    int i = 0;
    int j = 0;
    int written = 0;
    int sum = 0;
    int threshold = gate;

    while (i < n && j < m) {
        int out_index = written * out_stride;
        if (out_index >= out_capacity) {
            break;
        }

        int va = *(a + i);
        int vb = *(b + j);
        int pick;

        if (va <= vb) {
            pick = va;
            i += 1;
        } else {
            pick = vb;
            j += 1;
        }

        if (pick >= threshold || (written & 1)) {
            out[out_index] = pick;
            sum += pick;
            written += 1;
            threshold = (threshold + pick) / 2;
        } else {
            threshold -= (threshold - pick) / 3;
        }
    }

    int out_slots = (int)(((long long)out_capacity + (long long)out_stride - 1ll) / (long long)out_stride);
    ptrdiff_t out_byte_stride = (ptrdiff_t)out_stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t in_byte_stride = (ptrdiff_t)2 * (ptrdiff_t)sizeof(int);

    while (i < n && written < out_slots) {
        int remaining = (n - i + 1) / 2;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vin = __riscv_vlse32_v_i32m1(a + i, in_byte_stride, vl);
        vbool32_t msel = __riscv_vmsge_vx_i32m1_b32(vin, threshold, vl);

        size_t selected = __riscv_vcpop_m_b32(msel, vl);
        if (selected != 0) {
            size_t space = (size_t)(out_slots - written);
            size_t store_vl = selected < space ? selected : space;

            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vin, msel, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(out + (ptrdiff_t)written * (ptrdiff_t)out_stride), out_byte_stride, vpack, store_vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, store_vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vpack, vzero, store_vl);
            sum += __riscv_vmv_x_s_i32m1_i32(vred);

            written += (int)store_vl;
            if (store_vl != selected) {
                break;
            }
        }

        i += (int)vl * 2;
    }

    while (j < m && written < out_slots) {
        int remaining = (m - j + 1) / 2;
        size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
        vint32m1_t vin = __riscv_vlse32_v_i32m1(b + j, in_byte_stride, vl);
        vbool32_t msel = __riscv_vmsge_vx_i32m1_b32(vin, threshold, vl);

        size_t selected = __riscv_vcpop_m_b32(msel, vl);
        if (selected != 0) {
            size_t space = (size_t)(out_slots - written);
            size_t store_vl = selected < space ? selected : space;

            vint32m1_t vpack = __riscv_vcompress_vm_i32m1(vin, msel, vl);
            __riscv_vsse32_v_i32m1((int32_t *)(out + (ptrdiff_t)written * (ptrdiff_t)out_stride), out_byte_stride, vpack, store_vl);

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, store_vl);
            vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vpack, vzero, store_vl);
            sum += __riscv_vmv_x_s_i32m1_i32(vred);

            written += (int)store_vl;
            if (store_vl != selected) {
                break;
            }
        }

        j += (int)vl * 2;
    }

    return sum;
}
