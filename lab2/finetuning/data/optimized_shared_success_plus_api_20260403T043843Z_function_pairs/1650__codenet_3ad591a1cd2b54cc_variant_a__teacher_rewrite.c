/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1650
 * Dataset record id: teacher::codenet_3ad591a1cd2b54cc_variant_a::grounded_direct_v1
 * sample_id: codenet_3ad591a1cd2b54cc_variant_a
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
int score_strided_guess(int *a, const int *b, int n, int stride, int *hit_out, int *blow_out) {
    if (!a || !b || !hit_out || !blow_out || n <= 0 || stride <= 0) {
        return -1;
    }

    int hit = 0;
    int blow = 0;
    int mismatch_sum = 0;

    for (int i = 0; i < n; i += stride) {
        int *pa = a + i;
        int bi = *(b + i);
        if (*pa == bi) {
            *pa = 0;
            hit++;
        } else {
            int diff = *pa - bi;
            mismatch_sum += (diff < 0) ? -diff : diff;
        }
    }

    for (int i = 0; i < n; i += stride) {
        int *pa = a + i;
        if (*pa == 0) {
            continue;
        }
        for (int j = 0; j < n; j += stride) {
            if (i == j) {
                continue;
            }
            if (*pa == *(b + j)) {
                blow++;
                *pa = 0;
                break;
            }
        }
    }

    *hit_out = hit;
    *blow_out = blow;
    return mismatch_sum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int score_strided_guess(int *a, const int *b, int n, int stride, int *hit_out, int *blow_out)
{
    if (!a || !b || !hit_out || !blow_out || n <= 0 || stride <= 0) {
        return -1;
    }

    int hit = 0;
    int blow = 0;
    int mismatch_sum = 0;

    int count = (n + stride - 1) / stride;
    ptrdiff_t byte_stride = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    size_t vl_acc = __riscv_vsetvl_e32m1((size_t)count);
    vint32m1_t hit_acc = __riscv_vmv_v_x_i32m1(0, vl_acc);
    vint32m1_t mismatch_acc = __riscv_vmv_v_x_i32m1(0, vl_acc);

    for (int idx = 0; idx < count; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(count - idx));
        const int32_t *ap = (const int32_t *)(a + (ptrdiff_t)idx * (ptrdiff_t)stride);
        const int32_t *bp = (const int32_t *)(b + (ptrdiff_t)idx * (ptrdiff_t)stride);

        vint32m1_t va = __riscv_vlse32_v_i32m1(ap, byte_stride, vl);
        vint32m1_t vb = __riscv_vlse32_v_i32m1(bp, byte_stride, vl);

        vbool32_t m_eq = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);

        vint32m1_t va_zeroed = __riscv_vmerge_vxm_i32m1(va, 0, m_eq, vl);
        __riscv_vsse32_v_i32m1((int32_t *)(a + (ptrdiff_t)idx * (ptrdiff_t)stride), byte_stride, va_zeroed, vl);

        vbool32_t m_ne = __riscv_vmnot_m_b32(m_eq, vl);
        vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vhit = __riscv_vmerge_vxm_i32m1(vone, 0, m_ne, vl);
        hit_acc = __riscv_vadd_vv_i32m1(hit_acc, vhit, vl);

        vint32m1_t vdiff = __riscv_vsub_vv_i32m1(va, vb, vl);
        vbool32_t m_neg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
        vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
        vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, m_neg, vl);
        vint32m1_t vabs_masked = __riscv_vmerge_vxm_i32m1(vabs, 0, m_eq, vl);
        mismatch_acc = __riscv_vadd_vv_i32m1(mismatch_acc, vabs_masked, vl);

        idx += (int)vl;
    }

    __riscv_vsetvl_e32m1(vl_acc);
    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl_acc);

    vint32m1_t hit_red = __riscv_vredsum_vs_i32m1_i32m1(hit_acc, vzero, vl_acc);
    hit = __riscv_vmv_x_s_i32m1_i32(hit_red);

    vint32m1_t mismatch_red = __riscv_vredsum_vs_i32m1_i32m1(mismatch_acc, vzero, vl_acc);
    mismatch_sum = __riscv_vmv_x_s_i32m1_i32(mismatch_red);

    int table_size = 1;
    while (table_size < (count << 1)) {
        table_size <<= 1;
    }
    if (table_size < 2) {
        table_size = 2;
    }
    int32_t keys[table_size];
    int32_t counts[table_size];
    unsigned char used[table_size];
    for (int i = 0; i < table_size; ++i) {
        used[i] = 0;
        counts[i] = 0;
        keys[i] = 0;
    }

    for (int p = 0; p < count; ++p) {
        int key = *(b + p * stride);
        uint32_t h = (uint32_t)key * 2654435761u;
        int mask = table_size - 1;
        int pos = (int)(h & (uint32_t)mask);
        while (used[pos] && keys[pos] != (int32_t)key) {
            pos = (pos + 1) & mask;
        }
        if (!used[pos]) {
            used[pos] = 1;
            keys[pos] = (int32_t)key;
            counts[pos] = 1;
        } else {
            counts[pos] += 1;
        }
    }

    for (int p = 0; p < count; ++p) {
        int *pa = a + p * stride;
        int aval = *pa;
        if (aval == 0) {
            continue;
        }

        uint32_t h = (uint32_t)aval * 2654435761u;
        int mask = table_size - 1;
        int pos = (int)(h & (uint32_t)mask);
        while (used[pos] && keys[pos] != (int32_t)aval) {
            pos = (pos + 1) & mask;
        }

        int occ = 0;
        if (used[pos]) {
            occ = (int)counts[pos];
        }

        if (occ <= 0) {
            continue;
        }

        int bi = *(b + p * stride);
        int occ_excluding_self = occ - ((bi == aval) ? 1 : 0);
        if (occ_excluding_self > 0) {
            blow++;
            *pa = 0;
        }
    }

    *hit_out = hit;
    *blow_out = blow;
    return mismatch_sum;
}
