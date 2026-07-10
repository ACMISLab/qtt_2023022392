/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3298
 * Dataset record id: teacher::codenet_7d51f026bdc87d5f_variant_a::grounded_direct_v1
 * sample_id: codenet_7d51f026bdc87d5f_variant_a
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
int count_shifted_conflicts(const int *left, const int *right, int n, int stride, int radius) {
    int conflicts = 0;
    if (n <= 0) return 0;
    if (stride < 0) stride = -stride;
    if (stride == 0) stride = 1;
    if (radius < 0) radius = -radius;
    if (radius >= n) radius = n - 1;

    for (int i = 0; i < n; ++i) {
        int anchor = (i * stride) % n;
        int v = *(left + i);
        int matched_elsewhere = 0;

        for (int d = -radius; d <= radius; ++d) {
            int j = anchor + d;
            if (j < 0) j += n;
            else if (j >= n) j -= n;

            if (v == *(right + j) && i != j) {
                matched_elsewhere = 1;
                break;
            }
        }

        if (matched_elsewhere) {
            conflicts += 1;
        } else if (v == *(right + anchor)) {
            conflicts -= 1;
        }
    }

    return conflicts;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int count_shifted_conflicts(const int *left, const int *right, int n, int stride, int radius)
{
    int conflicts = 0;
    if (n <= 0) return 0;
    if (stride < 0) stride = -stride;
    if (stride == 0) stride = 1;
    if (radius < 0) radius = -radius;
    if (radius >= n) radius = n - 1;

    const int stride_mod = stride % n;
    int anchor = 0;

    if (radius == 0) {
        for (int i = 0; i < n; ++i) {
            int v = left[i];
            int rv = right[anchor];
            if (v == rv) {
                conflicts += (i == anchor) ? -1 : 1;
            }
            anchor += stride_mod;
            if (anchor >= n) anchor -= n;
        }
        return conflicts;
    }

    const size_t window_len = (size_t)radius * 2u + 1u;
    const size_t vlmax = __riscv_vsetvl_e32m1(window_len);
    const vuint32m1_t vzero_red = __riscv_vmv_v_x_u32m1(0u, vlmax);

    for (int i = 0; i < n; ++i) {
        const int v = left[i];

        int start = anchor - radius;
        if (start < 0) start += n;

        size_t len1 = (size_t)(n - start);
        if (len1 > window_len) len1 = window_len;
        const size_t len2 = window_len - len1;

        vuint32m1_t acc = __riscv_vmv_v_x_u32m1(0u, vlmax);

        // First segment: [start, start+len1)
        size_t off = 0;
        while (off < len1) {
            size_t vl = __riscv_vsetvl_e32m1(len1 - off);
            const int base = start + (int)off;

            vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(right + base), vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vr, v, vl);

            vuint32m1_t idx = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)base, vl);
            vbool32_t mself = __riscv_vmseq_vx_u32m1_b32(idx, (uint32_t)i, vl);
            vbool32_t m = __riscv_vmand_mm_b32(meq, __riscv_vmnot_m_b32(mself, vl), vl);

            const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
            const vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl);
            acc = __riscv_vadd_vv_u32m1_tu(acc, acc, inc, vl);

            off += vl;
        }

        // Second segment (wrap): [0, len2)
        off = 0;
        while (off < len2) {
            size_t vl = __riscv_vsetvl_e32m1(len2 - off);
            const int base = (int)off;

            vint32m1_t vr = __riscv_vle32_v_i32m1((const int32_t *)(right + base), vl);
            vbool32_t meq = __riscv_vmseq_vx_i32m1_b32(vr, v, vl);

            vuint32m1_t idx = __riscv_vadd_vx_u32m1(__riscv_vid_v_u32m1(vl), (uint32_t)base, vl);
            vbool32_t mself = __riscv_vmseq_vx_u32m1_b32(idx, (uint32_t)i, vl);
            vbool32_t m = __riscv_vmand_mm_b32(meq, __riscv_vmnot_m_b32(mself, vl), vl);

            const vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0u, vl);
            const vuint32m1_t inc = __riscv_vmerge_vxm_u32m1(vzero, 1u, m, vl);
            acc = __riscv_vadd_vv_u32m1_tu(acc, acc, inc, vl);

            off += vl;
        }

        const vuint32m1_t red = __riscv_vredsum_vs_u32m1_u32m1(acc, vzero_red, vlmax);
        uint32_t sum = 0;
        __riscv_vse32_v_u32m1(&sum, red, 1);

        if (sum) {
            conflicts += 1;
        } else if (v == right[anchor]) {
            conflicts -= 1;
        }

        anchor += stride_mod;
        if (anchor >= n) anchor -= n;
    }

    return conflicts;
}
