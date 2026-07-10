/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5443
 * Dataset record id: teacher::codenet_d87f241f08b68f70_variant_a::grounded_direct_v1
 * sample_id: codenet_d87f241f08b68f70_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long stride_partition_adjust(int *box, int n, int pivot_index, int stride) {
    if (box == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (pivot_index < 0) {
        pivot_index = 0;
    } else if (pivot_index >= n) {
        pivot_index = n - 1;
    }

    int pivot = box[pivot_index];
    int left = 0;
    int right = n - 1;
    long long reduction = 0;

    while (right >= 0 && (right % stride) != 0) {
        right--;
    }

    while (left <= right) {
        while (left <= right && box[left] < pivot) {
            reduction += box[left];
            left += stride;
        }
        while (left <= right && box[right] > pivot) {
            reduction -= box[right];
            right -= stride;
        }
        if (left <= right) {
            int tmp = box[left];
            box[left] = box[right];
            box[right] = tmp;
            if (box[left] == pivot || box[right] == pivot) {
                reduction += 1;
            }
            left += stride;
            right -= stride;
        }
    }

    int k = 0;
    while (k < n) {
        int v = box[k];
        if (v < pivot) {
            box[k] = v + 1;
            reduction += (long long)(pivot - v);
        } else if (v > pivot) {
            box[k] = v - 1;
            reduction -= (long long)(v - pivot);
        } else {
            reduction += v;
        }
        k += stride;
    }

    return reduction;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long stride_partition_adjust(int *box, int n, int pivot_index, int stride)
{
    if (box == 0 || n <= 0) {
        return 0;
    }
    if (stride <= 0) {
        stride = 1;
    }
    if (pivot_index < 0) {
        pivot_index = 0;
    } else if (pivot_index >= n) {
        pivot_index = n - 1;
    }

    int pivot = box[pivot_index];
    int left = 0;
    int right = n - 1;
    long long reduction = 0;

    while (right >= 0 && (right % stride) != 0) {
        right--;
    }

    while (left <= right) {
        while (left <= right && box[left] < pivot) {
            reduction += box[left];
            left += stride;
        }
        while (left <= right && box[right] > pivot) {
            reduction -= box[right];
            right -= stride;
        }
        if (left <= right) {
            int tmp = box[left];
            box[left] = box[right];
            box[right] = tmp;
            if (box[left] == pivot || box[right] == pivot) {
                reduction += 1;
            }
            left += stride;
            right -= stride;
        }
    }

    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int32_t);
    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const size_t count = (size_t)(((n - 1) / stride) + 1);
    const size_t vec_blocks = (vlmax != 0) ? (count / vlmax) : 0;
    const size_t rem = count - (vec_blocks * vlmax);

    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);
    int k = 0;
    for (size_t blk = 0; blk < vec_blocks; ++blk) {
        const size_t vl = vlmax;

        vint32m1_t vsrc = __riscv_vlse32_v_i32m1((const int32_t *)(box + k), byte_stride, vl);
        vbool32_t mlt = __riscv_vmslt_vx_i32m1_b32(vsrc, pivot, vl);
        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vsrc, pivot, vl);

        vint32m1_t vinc = __riscv_vadd_vx_i32m1(vsrc, 1, vl);
        vint32m1_t vdec = __riscv_vadd_vx_i32m1(vsrc, -1, vl);
        vint32m1_t vout = vdec;
        vout = __riscv_vmerge_vvm_i32m1(vout, vsrc, meq, vl);
        vout = __riscv_vmerge_vvm_i32m1(vout, vinc, mlt, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(box + k), byte_stride, vout, vl);

        vint32m1_t vpivot = __riscv_vmv_v_x_i32m1(pivot, vl);
        vint32m1_t vdelta = __riscv_vsub_vv_i32m1(vpivot, vsrc, vl);
        vdelta = __riscv_vmerge_vxm_i32m1(vdelta, pivot, meq, vl);

        vint64m2_t vdelta64 = __riscv_vwadd_vx_i64m2(vdelta, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vdelta64, vl);

        k += stride * (int)vl;
    }

    if (vlmax != 0) {
        vint64m1_t vzero = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vsum = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero, vlmax);
        int64_t tmp;
        __riscv_vse64_v_i64m1(&tmp, vsum, 1);
        reduction += (long long)tmp;
    }

    for (size_t t = 0; t < rem; ++t) {
        int v = box[k];
        if (v < pivot) {
            box[k] = v + 1;
            reduction += (long long)(pivot - v);
        } else if (v > pivot) {
            box[k] = v - 1;
            reduction -= (long long)(v - pivot);
        } else {
            reduction += v;
        }
        k += stride;
    }

    return reduction;
}
