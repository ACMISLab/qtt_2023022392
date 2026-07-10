/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1919
 * Dataset record id: teacher::codenet_44ebae2341efb47c_variant_a::grounded_direct_v1
 * sample_id: codenet_44ebae2341efb47c_variant_a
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
long long reduce_with_periodic_suppression(const int *a, int n, int stride, unsigned char *keep) {
    if (a == 0 || keep == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (int period = 2; period < n; ++period) {
        if (keep[period] == 0) {
            continue;
        }

        int prev = period - 1;
        for (int j = period + stride; j < n; j += period) {
            const int *cur_ptr = a + j;
            const int *ref_ptr = a + prev;
            if (*cur_ptr <= *ref_ptr) {
                keep[j] = 0;
            } else {
                prev = j;
            }
        }
    }

    long long acc = 0;
    for (int i = 0; i < n; i += stride) {
        int v = *(a + i);
        if (keep[i]) {
            acc += v;
        } else if ((i / stride) & 1) {
            acc -= v;
        } else {
            acc += v / 2;
        }
    }

    return acc;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long reduce_with_periodic_suppression(const int *a, int n, int stride, unsigned char *keep)
{
    if (a == 0 || keep == 0 || n <= 0 || stride <= 0) {
        return 0;
    }

    for (int i = 0; i < n; ++i) {
        keep[i] = 1;
    }

    for (int period = 2; period < n; ++period) {
        if (keep[period] == 0) {
            continue;
        }

        int prev = period - 1;
        for (int j = period + stride; j < n; j += period) {
            const int *cur_ptr = a + j;
            const int *ref_ptr = a + prev;
            if (*cur_ptr <= *ref_ptr) {
                keep[j] = 0;
            } else {
                prev = j;
            }
        }
    }

    int terms = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);
    ptrdiff_t keep_stride = (ptrdiff_t)stride;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)terms);
    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

    for (int t = 0; t < terms;) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(terms - t));
        ptrdiff_t base_idx = (ptrdiff_t)t * (ptrdiff_t)stride;

        vint32m1_t vv = __riscv_vlse32_v_i32m1((const int32_t *)(a + base_idx), byte_stride, vl);
        vuint8mf4_t vk = __riscv_vlse8_v_u8mf4((const uint8_t *)(keep + base_idx), keep_stride, vl);
        vbool32_t m_keep = __riscv_vmsne_vx_u8mf4_b32(vk, 0, vl);

        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vseq = __riscv_vadd_vx_u32m1(vid, (uint32_t)t, vl);
        vuint32m1_t vpar = __riscv_vand_vx_u32m1(vseq, 1u, vl);
        vbool32_t m_odd = __riscv_vmsne_vx_u32m1_b32(vpar, 0u, vl);

        vint32m1_t vneg = __riscv_vneg_v_i32m1(vv, vl);
        vint32m1_t vhalf = __riscv_vdiv_vx_i32m1(vv, 2, vl);
        vint32m1_t valt = __riscv_vmerge_vvm_i32m1(vhalf, vneg, m_odd, vl);
        vint32m1_t vcontrib = __riscv_vmerge_vvm_i32m1(valt, vv, m_keep, vl);

        vint64m2_t vw = __riscv_vwadd_vx_i64m2(vcontrib, 0, vl);
        vacc = __riscv_vadd_vv_i64m2(vacc, vw, vl);

        t += (int)vl;
    }

    __riscv_vsetvl_e64m2(vlmax);
    vint64m1_t vinit = __riscv_vmv_v_x_i64m1(0, 1);
    vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vinit, vlmax);
    return (long long)__riscv_vmv_x_s_i64m1_i64(vred);
}
