/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1247
 * Dataset record id: teacher::codenet_2c7a78d5af00a2c5_simple_seed::grounded_direct_v1
 * sample_id: codenet_2c7a78d5af00a2c5_simple_seed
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
void fall(int *restrict row, int *restrict next, int h) {
    int cnt = h - 1;
    for (int i = 0; i < h; ++i) {
        next[i] = 0;
    }
    for (int i = h - 1; i >= 0; --i) {
        if (row[i] != 0) {
            next[i] = cnt;
            --cnt;
        }
    }
    for (int i = h - 1; i >= 0; --i) {
        if (row[i] != 0) {
            row[next[i]] = row[i];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void fall(int *restrict row, int *restrict next, int h)
{
    if (h <= 0) {
        return;
    }

    int32_t *nbase = (int32_t *)next;
    size_t n = (size_t)h;
    size_t off = 0;
    size_t vlmax = __riscv_vsetvlmax_e32m8();
    vint32m8_t vzero8 = __riscv_vmv_v_x_i32m8(0, vlmax);
    for (; off + vlmax <= n; off += vlmax) {
        __riscv_vse32_v_i32m8(nbase + off, vzero8, vlmax);
    }
    if (off < n) {
        size_t vl = __riscv_vsetvl_e32m8(n - off);
        vint32m8_t vzero = __riscv_vmv_v_x_i32m8(0, vl);
        __riscv_vse32_v_i32m8(nbase + off, vzero, vl);
    }

    const long neg_stride_bytes = -(long)sizeof(int32_t);

    int cnt = h - 1;
    for (int i = h - 1; i >= 0; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(i + 1));
        int start = i + 1 - (int)vl;

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(row + start), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);
        size_t nz = __riscv_vcpop_m_b32(m, vl);

        if (nz) {
            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vlast = __riscv_vmv_v_x_u32m1((uint32_t)(vl - 1), vl);
            vuint32m1_t ridx = __riscv_vsub_vv_u32m1(vlast, vid, vl);

            vint32m1_t vrev = __riscv_vrgather_vv_i32m1(v, ridx, vl);
            vbool32_t mrev = __riscv_vmsne_vx_i32m1_b32(vrev, 0, vl);

            vuint32m1_t off_rev = __riscv_viota_m_u32m1(mrev, vl);
            vuint32m1_t off_lane = __riscv_vrgather_vv_u32m1(off_rev, ridx, vl);

            vuint32m1_t vcnt = __riscv_vmv_v_x_u32m1((uint32_t)cnt, vl);
            vuint32m1_t vdest = __riscv_vsub_vv_u32m1(vcnt, off_lane, vl);
            __riscv_vse32_v_u32m1_m(m, (uint32_t *)(next + start), vdest, vl);

            vint32m1_t packed = __riscv_vcompress_vm_i32m1(vrev, mrev, vl);
            size_t vl_store = __riscv_vsetvl_e32m1(nz);
            __riscv_vsse32_v_i32m1((int32_t *)(row + cnt), neg_stride_bytes, packed, vl_store);

            cnt -= (int)nz;
        }

        i = start - 1;
    }
}
