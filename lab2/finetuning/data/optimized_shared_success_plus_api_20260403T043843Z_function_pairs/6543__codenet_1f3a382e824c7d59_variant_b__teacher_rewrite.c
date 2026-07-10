/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6543
 * Dataset record id: teacher::codenet_1f3a382e824c7d59_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_1f3a382e824c7d59_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
 * profile_bucket: mat2d_int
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
int evaluate_guess_grid(const int *imagine, const int *guess, int rows, int cols, int stride, int *hit, int *blow) {
    int exact = 0;
    int near = 0;

    if (imagine == 0 || guess == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        if (hit) *hit = 0;
        if (blow) *blow = 0;
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        const int *im_row = imagine + r * stride;
        const int *gs_row = guess + r * stride;

        for (int c = 0; c < cols; ++c) {
            int v = gs_row[c];
            if (v == im_row[c]) {
                exact++;
                continue;
            }

            int found = 0;
            int r0 = (r > 0) ? r - 1 : r;
            int r1 = (r + 1 < rows) ? r + 1 : r;
            int c0 = (c > 0) ? c - 1 : c;
            int c1 = (c + 1 < cols) ? c + 1 : c;

            for (int nr = r0; nr <= r1 && !found; ++nr) {
                const int *nb_row = imagine + nr * stride;
                for (int nc = c0; nc <= c1; ++nc) {
                    if (nr == r && nc == c) continue;
                    if (nb_row[nc] == v) {
                        found = 1;
                        break;
                    }
                }
            }

            near += found;
        }
    }

    if (hit) *hit = exact;
    if (blow) *blow = near;
    return exact * 3 + near;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evaluate_guess_grid(const int *imagine, const int *guess, int rows, int cols, int stride, int *hit, int *blow)
{
    if (imagine == 0 || guess == 0 || rows <= 0 || cols <= 0 || stride < cols) {
        if (hit) *hit = 0;
        if (blow) *blow = 0;
        return 0;
    }

    const size_t vlmax = __riscv_vsetvlmax_e32m1();
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vuint32m1_t vzero_u32 = __riscv_vmv_v_x_u32m1(0u, vlmax);

    vuint32m1_t exact_acc = vzero_u32;
    vuint32m1_t near_acc = vzero_u32;
    int near_scalar = 0;

    for (int r = 0; r < rows; ++r) {
        const int32_t *im_row = (const int32_t *)(imagine + (ptrdiff_t)r * stride);
        const int32_t *gs_row = (const int32_t *)(guess + (ptrdiff_t)r * stride);

        for (int c = 0; c < cols; c += (int)vlmax) {
            const size_t rem = (size_t)(cols - c);
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

            const vint32m1_t v_guess = __riscv_vle32_v_i32m1_m(m, gs_row + c, vlmax);
            const vint32m1_t v_im = __riscv_vle32_v_i32m1_m(m, im_row + c, vlmax);

            vbool32_t eq = __riscv_vmseq_vv_i32m1_b32(v_guess, v_im, vlmax);
            eq = __riscv_vmand_mm_b32(eq, m, vlmax);

            const vuint32m1_t eq01 = __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, eq, vlmax);
            exact_acc = __riscv_vadd_vv_u32m1(exact_acc, eq01, vlmax);
        }

        if (r == 0 || r == rows - 1 || cols < 3) {
            for (int c = 0; c < cols; ++c) {
                const int32_t v = gs_row[c];
                if (v == im_row[c]) continue;

                int found = 0;
                const int r0 = (r > 0) ? (r - 1) : r;
                const int r1 = (r + 1 < rows) ? (r + 1) : r;
                const int c0 = (c > 0) ? (c - 1) : c;
                const int c1 = (c + 1 < cols) ? (c + 1) : c;

                for (int nr = r0; nr <= r1 && !found; ++nr) {
                    const int32_t *nb_row = (const int32_t *)(imagine + (ptrdiff_t)nr * stride);
                    for (int nc = c0; nc <= c1; ++nc) {
                        if (nr == r && nc == c) continue;
                        if (nb_row[nc] == v) {
                            found = 1;
                            break;
                        }
                    }
                }
                near_scalar += found;
            }
            continue;
        }

        const int32_t *im_up = (const int32_t *)(imagine + (ptrdiff_t)(r - 1) * stride);
        const int32_t *im_dn = (const int32_t *)(imagine + (ptrdiff_t)(r + 1) * stride);

        for (int c = 0; c < cols; c += (cols - 1)) {
            const int32_t v = gs_row[c];
            if (v == im_row[c]) continue;

            int found = 0;
            const int c0 = (c > 0) ? (c - 1) : c;
            const int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int nr = r - 1; nr <= r + 1 && !found; ++nr) {
                const int32_t *nb_row = (const int32_t *)(imagine + (ptrdiff_t)nr * stride);
                for (int nc = c0; nc <= c1; ++nc) {
                    if (nr == r && nc == c) continue;
                    if (nb_row[nc] == v) {
                        found = 1;
                        break;
                    }
                }
            }
            near_scalar += found;
            if (cols == 1) break;
        }

        for (int c = 1; c < cols - 1; c += (int)vlmax) {
            const size_t rem = (size_t)((cols - 1) - c);
            const vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, rem, vlmax);

            const vint32m1_t v_guess = __riscv_vle32_v_i32m1_m(m, gs_row + c, vlmax);
            const vint32m1_t v_center = __riscv_vle32_v_i32m1_m(m, im_row + c, vlmax);

            vbool32_t eq = __riscv_vmseq_vv_i32m1_b32(v_guess, v_center, vlmax);
            eq = __riscv_vmand_mm_b32(eq, m, vlmax);
            vbool32_t mismatch = __riscv_vmnot_m_b32(eq, vlmax);
            mismatch = __riscv_vmand_mm_b32(mismatch, m, vlmax);

            const vint32m1_t up_l = __riscv_vle32_v_i32m1_m(m, im_up + (c - 1), vlmax);
            const vint32m1_t up_c = __riscv_vle32_v_i32m1_m(m, im_up + c, vlmax);
            const vint32m1_t up_r = __riscv_vle32_v_i32m1_m(m, im_up + (c + 1), vlmax);
            const vint32m1_t ct_l = __riscv_vle32_v_i32m1_m(m, im_row + (c - 1), vlmax);
            const vint32m1_t ct_r = __riscv_vle32_v_i32m1_m(m, im_row + (c + 1), vlmax);
            const vint32m1_t dn_l = __riscv_vle32_v_i32m1_m(m, im_dn + (c - 1), vlmax);
            const vint32m1_t dn_c = __riscv_vle32_v_i32m1_m(m, im_dn + c, vlmax);
            const vint32m1_t dn_r = __riscv_vle32_v_i32m1_m(m, im_dn + (c + 1), vlmax);

            vbool32_t found = __riscv_vmseq_vv_i32m1_b32(v_guess, up_l, vlmax);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(v_guess, up_c, vlmax), vlmax);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(v_guess, up_r, vlmax), vlmax);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(v_guess, ct_l, vlmax), vlmax);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(v_guess, ct_r, vlmax), vlmax);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(v_guess, dn_l, vlmax), vlmax);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(v_guess, dn_c, vlmax), vlmax);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(v_guess, dn_r, vlmax), vlmax);

            found = __riscv_vmand_mm_b32(found, mismatch, vlmax);
            const vuint32m1_t found01 = __riscv_vmerge_vxm_u32m1(vzero_u32, 1u, found, vlmax);
            near_acc = __riscv_vadd_vv_u32m1(near_acc, found01, vlmax);
        }
    }

    const vuint32m1_t exact_red = __riscv_vredsum_vs_u32m1_u32m1(exact_acc, vzero_u32, vlmax);
    const vuint32m1_t near_red = __riscv_vredsum_vs_u32m1_u32m1(near_acc, vzero_u32, vlmax);

    const uint32_t exact = __riscv_vmv_x_s_u32m1_u32(exact_red);
    const uint32_t near_vec = __riscv_vmv_x_s_u32m1_u32(near_red);
    const int near = (int)near_vec + near_scalar;

    if (hit) *hit = (int)exact;
    if (blow) *blow = near;
    return (int)exact * 3 + near;
}
