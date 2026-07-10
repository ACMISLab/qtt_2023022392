/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1305
 * Dataset record id: teacher::codenet_2e87d735f876c421_variant_a::grounded_direct_v1
 * sample_id: codenet_2e87d735f876c421_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long merge_stride_reduce(int *arr, int *tmp, int left, int mid, int right, int stride, int gate) {
    if (arr == 0 || tmp == 0 || left < 0 || left > mid || mid >= right) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int i = left;
    int j = mid + 1;
    int k = left;
    long long score = 0;

    while (i <= mid && j <= right) {
        int lv = *(arr + i);
        int rv = *(arr + j);

        if (lv <= rv) {
            *(tmp + k) = lv;
            if (((k - left) % stride) == 0 && lv < gate) {
                score += (long long)(gate - lv);
            }
            i++;
        } else {
            *(tmp + k) = rv;
            score += (long long)(mid - i + 1);

            if (((k - left) % stride) == 0) {
                long long diff = (long long)lv - (long long)rv;
                if (diff > (long long)gate) {
                    score += diff - (long long)gate;
                }
            }
            j++;
        }
        k++;
    }

    while (i <= mid) {
        int v = *(arr + i);
        *(tmp + k) = v;
        if (((k - left) % stride) == 0 && v < gate) {
            score += (long long)(gate - v);
        }
        i++;
        k++;
    }

    while (j <= right) {
        int v = *(arr + j);
        *(tmp + k) = v;
        if (((k - left) % stride) == 0 && v > gate) {
            score += (long long)(v - gate);
        }
        j++;
        k++;
    }

    k = left;
    while (k <= right) {
        int v = *(tmp + k);
        if (((k - left) % stride) == 0 && v > gate) {
            v = gate + (v - gate) / 2;
        }
        *(arr + k) = v;
        if ((v & 1) != 0) {
            score += 1;
        }
        k++;
    }

    return score;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long merge_stride_reduce(int *arr, int *tmp, int left, int mid, int right, int stride, int gate)
{
    if (arr == 0 || tmp == 0 || left < 0 || left > mid || mid >= right) {
        return 0;
    }
    if (stride < 1) {
        stride = 1;
    }

    int i = left;
    int j = mid + 1;
    int k = left;
    long long score = 0;

    while (i <= mid && j <= right) {
        int lv = *(arr + i);
        int rv = *(arr + j);

        if (lv <= rv) {
            *(tmp + k) = lv;
            if (((k - left) % stride) == 0 && lv < gate) {
                score += (long long)(gate - lv);
            }
            i++;
        } else {
            *(tmp + k) = rv;
            score += (long long)(mid - i + 1);

            if (((k - left) % stride) == 0) {
                long long diff = (long long)lv - (long long)rv;
                if (diff > (long long)gate) {
                    score += diff - (long long)gate;
                }
            }
            j++;
        }
        k++;
    }

    while (i <= mid) {
        int v = *(arr + i);
        *(tmp + k) = v;
        if (((k - left) % stride) == 0 && v < gate) {
            score += (long long)(gate - v);
        }
        i++;
        k++;
    }

    while (j <= right) {
        int v = *(arr + j);
        *(tmp + k) = v;
        if (((k - left) % stride) == 0 && v > gate) {
            score += (long long)(v - gate);
        }
        j++;
        k++;
    }

    k = left;
    if (stride == 1) {
        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t odd_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        int remaining = right - k + 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(tmp + k, vl);

            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, gate, vl);
            vint32m1_t diff = __riscv_vsub_vx_i32m1(v, gate, vl);
            vint32m1_t half = __riscv_vsra_vx_i32m1(diff, 1, vl);
            vint32m1_t vnew = __riscv_vadd_vx_i32m1(half, gate, vl);
            v = __riscv_vmerge_vvm_i32m1(v, vnew, m_gt, vl);
            __riscv_vse32_v_i32m1(arr + k, v, vl);

            vint32m1_t vand1 = __riscv_vand_vx_i32m1(v, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m_odd, vl);
            odd_acc = __riscv_vadd_vv_i32m1(odd_acc, vone, vl);

            k += (int)vl;
            remaining -= (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(odd_acc, vzero, vlmax);
        int32_t partial[1];
        __riscv_vse32_v_i32m1(partial, vred, 1);
        score += (long long)partial[0];
    } else {
        int remaining = right - k + 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(tmp + k, vl);
            __riscv_vse32_v_i32m1(arr + k, v, vl);
            k += (int)vl;
            remaining -= (int)vl;
        }

        int pos_count = (right - left) / stride + 1;
        ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
        int idx = 0;
        while (idx < pos_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(pos_count - idx));
            int *base = arr + left + idx * stride;
            vint32m1_t v = __riscv_vlse32_v_i32m1(base, byte_stride, vl);
            vbool32_t m_gt = __riscv_vmsgt_vx_i32m1_b32(v, gate, vl);
            vint32m1_t diff = __riscv_vsub_vx_i32m1(v, gate, vl);
            vint32m1_t half = __riscv_vsra_vx_i32m1(diff, 1, vl);
            vint32m1_t vnew = __riscv_vadd_vx_i32m1(half, gate, vl);
            v = __riscv_vmerge_vvm_i32m1(v, vnew, m_gt, vl);
            __riscv_vsse32_v_i32m1(base, byte_stride, v, vl);
            idx += (int)vl;
        }

        size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
        vint32m1_t odd_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

        k = left;
        remaining = right - k + 1;
        while (remaining > 0) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);
            vint32m1_t v = __riscv_vle32_v_i32m1(arr + k, vl);
            vint32m1_t vand1 = __riscv_vand_vx_i32m1(v, 1, vl);
            vbool32_t m_odd = __riscv_vmsne_vx_i32m1_b32(vand1, 0, vl);
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vzero, 1, m_odd, vl);
            odd_acc = __riscv_vadd_vv_i32m1(odd_acc, vone, vl);
            k += (int)vl;
            remaining -= (int)vl;
        }

        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(odd_acc, vzero, vlmax);
        int32_t partial[1];
        __riscv_vse32_v_i32m1(partial, vred, 1);
        score += (long long)partial[0];
    }

    return score;
}
