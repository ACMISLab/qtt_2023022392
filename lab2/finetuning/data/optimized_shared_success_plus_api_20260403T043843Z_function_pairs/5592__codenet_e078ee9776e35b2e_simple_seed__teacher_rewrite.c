/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5592
 * Dataset record id: teacher::codenet_e078ee9776e35b2e_simple_seed::grounded_direct_v1
 * sample_id: codenet_e078ee9776e35b2e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_simple_seed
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
int build_desc_number(int *restrict aa, int L) {
    if (L <= 0) {
        return 0;
    }

    for (int i = 0; i < L - 1; ++i) {
        int max_idx = i;
        for (int j = i + 1; j < L; ++j) {
            if (aa[j] > aa[max_idx]) {
                max_idx = j;
            }
        }
        if (max_idx != i) {
            int tmp = aa[i];
            aa[i] = aa[max_idx];
            aa[max_idx] = tmp;
        }
    }

    int ret = 0;
    for (int i = 0; i < L; ++i) {
        ret = ret * 10 + aa[i];
    }

    return ret;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int build_desc_number(int *restrict aa, int L)
{
    if (L <= 0) {
        return 0;
    }

    for (int i = 0; i < L - 1; ++i) {
        int max_idx = i;

        size_t remaining = (size_t)(L - i);
        size_t vlmax = __riscv_vsetvl_e32m1(remaining);

        vint32m1_t vmaxv = __riscv_vle32_v_i32m1((const int32_t *)(aa + i), vlmax);
        vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
        vuint32m1_t vidxv = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vlmax);

        int j = i + (int)vlmax;
        while (j < L) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(L - j));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(aa + j), vl);

            vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vjidx = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);

            vbool32_t m = __riscv_vmsgt_vv_i32m1_b32(v, vmaxv, vl);
            vmaxv = __riscv_vmerge_vvm_i32m1(vmaxv, v, m, vl);
            vidxv = __riscv_vmerge_vvm_u32m1(vidxv, vjidx, m, vl);

            j += (int)vl;
        }

        vint32m1_t vinit = __riscv_vmv_v_x_i32m1(aa[i], vlmax);
        vint32m1_t vmax1 = __riscv_vredmax_vs_i32m1_i32m1(vmaxv, vinit, vlmax);
        int32_t out_buf[1];
        size_t vl1 = __riscv_vsetvl_e32m1((size_t)1);
        __riscv_vse32_v_i32m1(out_buf, vmax1, vl1);
        int32_t max_val = out_buf[0];

        vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vmaxv, max_val, vlmax);
        vuint32m1_t vsentinel = __riscv_vmv_v_x_u32m1(0xffffffffu, vlmax);
        vuint32m1_t vidxcand = __riscv_vmerge_vvm_u32m1(vsentinel, vidxv, meq, vlmax);
        vuint32m1_t vmin1 = __riscv_vredminu_vs_u32m1_u32m1(vidxcand, vsentinel, vlmax);
        uint32_t out_idx[1];
        __riscv_vse32_v_u32m1(out_idx, vmin1, vl1);
        max_idx = (int)out_idx[0];

        if (max_idx != i) {
            int tmp = aa[i];
            aa[i] = aa[max_idx];
            aa[max_idx] = tmp;
        }
    }

    int ret = 0;
    for (int i = 0; i < L; ++i) {
        ret = ret * 10 + aa[i];
    }

    return ret;
}
