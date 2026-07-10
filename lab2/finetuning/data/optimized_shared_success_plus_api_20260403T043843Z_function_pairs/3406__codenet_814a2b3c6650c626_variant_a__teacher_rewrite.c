/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3406
 * Dataset record id: teacher::codenet_814a2b3c6650c626_variant_a::grounded_direct_v1
 * sample_id: codenet_814a2b3c6650c626_variant_a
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
int gather_strided_peaks(const int *data, int n, int stride, int *keep, int *out_idx) {
    int i, j, count = 0;

    if (!data || !keep || !out_idx || n <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (i = 0; i < n; ++i) {
        if (keep[i] == 0) {
            continue;
        }
        for (j = i + stride; j < n; j += stride) {
            if (data[j] > data[i]) {
                keep[i] = 0;
                break;
            }
            if (data[j] == data[i]) {
                keep[j] = 0;
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (keep[i]) {
            out_idx[count++] = i;
        }
    }

    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int gather_strided_peaks(const int *data, int n, int stride, int *keep, int *out_idx)
{
    int i, j, count = 0;

    if (!data || !keep || !out_idx || n <= 0 || stride <= 0) {
        return 0;
    }

    for (i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1(keep + i, vone, vl);
        i += (int)vl;
    }

    {
        long byte_stride = (long)stride * (long)sizeof(int);

        for (i = 0; i < n; ++i) {
            if (keep[i] == 0) {
                continue;
            }

            {
                int pivot = data[i];
                for (j = i + stride; j < n; ) {
                    int rem = ((n - 1 - j) / stride) + 1;
                    size_t vl = __riscv_vsetvl_e32m1((size_t)rem);

                    vint32m1_t vdata =
                        __riscv_vlse32_v_i32m1(data + j, byte_stride, vl);
                    vbool32_t mgt =
                        __riscv_vmsgt_vx_i32m1_b32(vdata, pivot, vl);
                    long first_gt = __riscv_vfirst_m_b32(mgt, vl);

                    vbool32_t meq =
                        __riscv_vmseq_vx_i32m1_b32(vdata, pivot, vl);
                    if (first_gt >= 0) {
                        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                        vbool32_t mprefix = __riscv_vmsltu_vx_u32m1_b32(
                            vid, (unsigned int)first_gt, vl);
                        meq = __riscv_vmand_mm_b32(meq, mprefix, vl);
                    }

                    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                    __riscv_vsse32_v_i32m1_m(meq, keep + j, byte_stride, vzero,
                                             vl);

                    if (first_gt >= 0) {
                        keep[i] = 0;
                        break;
                    }

                    j += (int)vl * stride;
                }
            }
        }
    }

    for (i = 0; i < n; ++i) {
        if (keep[i]) {
            out_idx[count++] = i;
        }
    }

    return count;
}
