/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4479
 * Dataset record id: teacher::codenet_acc65836744f1a27_variant_a::grounded_direct_v1
 * sample_id: codenet_acc65836744f1a27_variant_a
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
int reverse_stride_filter_reduce(const int *arr, int n, int start_pos, int end_pos, int step, int pivot, int *selected, int selected_cap, long long *sum_out) {
    if (!arr || !selected || !sum_out) return -1;
    if (n <= 0 || step <= 0 || selected_cap < 0) return -1;
    if (start_pos < 0 || end_pos < 0 || start_pos >= n || end_pos >= n || start_pos < end_pos) return -1;

    long long acc = 0;
    int written = 0;
    int offset = 0;

    for (int i = start_pos; i >= end_pos; --i) {
        if (offset % step != 0) {
            offset++;
            continue;
        }

        const int *p = arr + i;
        int v = *p;
        int adjusted = (v > pivot) ? (v - pivot) : (pivot - v);

        acc += adjusted;

        if ((v & 1) == 0 && written < selected_cap) {
            selected[written] = adjusted;
            written++;
        }

        offset++;
    }

    *sum_out = acc;
    return written;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int reverse_stride_filter_reduce(const int *arr, int n, int start_pos, int end_pos, int step, int pivot, int *selected, int selected_cap, long long *sum_out)
{
    if (!arr || !selected || !sum_out) return -1;
    if (n <= 0 || step <= 0 || selected_cap < 0) return -1;
    if (start_pos < 0 || end_pos < 0 || start_pos >= n || end_pos >= n || start_pos < end_pos) return -1;

    int written = 0;

    int span = start_pos - end_pos;
    int process_count = span / step + 1;
    ptrdiff_t byte_stride = -((ptrdiff_t)step * (ptrdiff_t)sizeof(int));

    size_t vlmax = __riscv_vsetvlmax_e64m2();
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int k = 0; k < process_count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(process_count - k));
        const int *base = arr + (start_pos - k * step);

        vint32m1_t vv = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
        vbool32_t gt = __riscv_vmsgt_vx_i32m1_b32(vv, pivot, vl);
        vint32m1_t sub_hi = __riscv_vsub_vx_i32m1(vv, pivot, vl);
        vint32m1_t sub_lo = __riscv_vrsub_vx_i32m1(vv, pivot, vl);
        vint32m1_t adjusted = __riscv_vmerge_vvm_i32m1(sub_lo, sub_hi, gt, vl);

        vint64m2_t adj64 = __riscv_vwadd_vx_i64m2(adjusted, 0, vl);
        vacc = __riscv_vadd_vv_i64m2_tu(vacc, vacc, adj64, vl);

        if (written < selected_cap) {
            vint32m1_t vlsb = __riscv_vand_vx_i32m1(vv, 1, vl);
            vbool32_t even = __riscv_vmseq_vx_i32m1_b32(vlsb, 0, vl);
            size_t pop = __riscv_vcpop_m_b32(even, vl);
            int remaining = selected_cap - written;
            if (pop != 0 && remaining > 0) {
                size_t take = pop < (size_t)remaining ? pop : (size_t)remaining;
                vint32m1_t packed = __riscv_vcompress_vm_i32m1(adjusted, even, vl);
                __riscv_vse32_v_i32m1(selected + written, packed, take);
                written += (int)take;
            }
        }

        k += (int)vl;
    }

    vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
    int64_t acc_buf[1];
    __riscv_vse64_v_i64m1(acc_buf, vred, 1);

    *sum_out = (long long)acc_buf[0];
    return written;
}
