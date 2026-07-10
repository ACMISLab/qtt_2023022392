/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2605
 * Dataset record id: teacher::codenet_5eb4f7bf53f9da9c_variant_b::grounded_direct_v1
 * sample_id: codenet_5eb4f7bf53f9da9c_variant_b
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
void build_prime_neighborhood_scores(const int *matrix, int rows, int cols, int max_value, int *prime_flag, int *prime_prefix, int *scores)
{
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ++i) {
        prime_flag[i] = 1;
    }
    prime_flag[0] = 0;
    if (max_value >= 1) {
        prime_flag[1] = 0;
    }

    for (int p = 2; p * p <= max_value; ++p) {
        if (!prime_flag[p]) {
            continue;
        }
        for (int multiple = p * p; multiple <= max_value; multiple += p) {
            prime_flag[multiple] = 0;
        }
    }

    prime_prefix[0] = prime_flag[0];
    for (int i = 1; i <= max_value; ++i) {
        prime_prefix[i] = prime_prefix[i - 1] + prime_flag[i];
    }

    for (int br = 0; br < rows; br += 4) {
        int br_end = br + 4;
        if (br_end > rows) {
            br_end = rows;
        }

        for (int bc = 0; bc < cols; bc += 4) {
            int bc_end = bc + 4;
            if (bc_end > cols) {
                bc_end = cols;
            }

            for (int r = br; r < br_end; ++r) {
                const int *row_ptr = matrix + r * cols;

                for (int c = bc; c < bc_end; ++c) {
                    int r0 = (r > 0) ? (r - 1) : r;
                    int r1 = (r + 1 < rows) ? (r + 1) : r;
                    int c0 = (c > 0) ? (c - 1) : c;
                    int c1 = (c + 1 < cols) ? (c + 1) : c;

                    int acc = 0;
                    for (int nr = r0; nr <= r1; ++nr) {
                        const int *nbr_ptr = matrix + nr * cols;
                        for (int nc = c0; nc <= c1; ++nc) {
                            long long raw = (long long)nbr_ptr[nc];
                            if (raw < 0) {
                                raw = -raw;
                            }
                            if (raw > max_value) {
                                raw = max_value;
                            }

                            int v = (int)raw;
                            int lo = (v >= 12) ? (v - 12) : 0;
                            int band = prime_prefix[v] - (lo > 0 ? prime_prefix[lo - 1] : 0);
                            acc += band;
                        }
                    }

                    long long center_raw = (long long)row_ptr[c];
                    if (center_raw < 0) {
                        center_raw = -center_raw;
                    }
                    if (center_raw > max_value) {
                        center_raw = max_value;
                    }
                    int center = (int)center_raw;

                    scores[r * cols + c] = acc + prime_flag[center];
                }
            }
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_neighborhood_scores(const int *matrix, int rows, int cols, int max_value, int *prime_flag, int *prime_prefix, int *scores)
{
    if (rows <= 0 || cols <= 0 || max_value < 0) {
        return;
    }

    for (int i = 0; i <= max_value; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(max_value - i + 1));
        vint32m1_t vones = __riscv_vmv_v_x_i32m1(1, vl);
        __riscv_vse32_v_i32m1((int32_t *)(prime_flag + i), vones, vl);
        i += (int)vl;
    }

    prime_flag[0] = 0;
    if (max_value >= 1) {
        prime_flag[1] = 0;
    }

    for (int p = 2; p * p <= max_value; ++p) {
        if (!prime_flag[p]) {
            continue;
        }
        for (int multiple = p * p; multiple <= max_value; multiple += p) {
            prime_flag[multiple] = 0;
        }
    }

    prime_prefix[0] = prime_flag[0];
    for (int v = 1; v <= max_value; ++v) {
        prime_prefix[v] = prime_prefix[v - 1] + prime_flag[v];
    }

    const int32_t *pp = (const int32_t *)prime_prefix;
    const int32_t *pf = (const int32_t *)prime_flag;
    int32_t *out = (int32_t *)scores;

    if (rows < 3 || cols < 3) {
        for (int r = 0; r < rows; ++r) {
            const int *row_ptr = matrix + r * cols;
            for (int c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int acc = 0;
                for (int nr = r0; nr <= r1; ++nr) {
                    const int *nbr_ptr = matrix + nr * cols;
                    for (int nc = c0; nc <= c1; ++nc) {
                        long long raw = (long long)nbr_ptr[nc];
                        if (raw < 0) {
                            raw = -raw;
                        }
                        if (raw > max_value) {
                            raw = max_value;
                        }

                        int v = (int)raw;
                        int lo = (v >= 12) ? (v - 12) : 0;
                        int band = prime_prefix[v] - (lo > 0 ? prime_prefix[lo - 1] : 0);
                        acc += band;
                    }
                }

                long long center_raw = (long long)row_ptr[c];
                if (center_raw < 0) {
                    center_raw = -center_raw;
                }
                if (center_raw > max_value) {
                    center_raw = max_value;
                }
                int center = (int)center_raw;

                out[r * cols + c] = acc + prime_flag[center];
            }
        }
        return;
    }

    const int32_t *mat = (const int32_t *)matrix;

    for (int r = 0; r < rows; ++r) {
        const int *row_ptr = matrix + r * cols;

        if (r == 0 || r == rows - 1) {
            for (int c = 0; c < cols; ++c) {
                int r0 = (r > 0) ? (r - 1) : r;
                int r1 = (r + 1 < rows) ? (r + 1) : r;
                int c0 = (c > 0) ? (c - 1) : c;
                int c1 = (c + 1 < cols) ? (c + 1) : c;

                int acc = 0;
                for (int nr = r0; nr <= r1; ++nr) {
                    const int *nbr_ptr = matrix + nr * cols;
                    for (int nc = c0; nc <= c1; ++nc) {
                        long long raw = (long long)nbr_ptr[nc];
                        if (raw < 0) {
                            raw = -raw;
                        }
                        if (raw > max_value) {
                            raw = max_value;
                        }

                        int v = (int)raw;
                        int lo = (v >= 12) ? (v - 12) : 0;
                        int band = prime_prefix[v] - (lo > 0 ? prime_prefix[lo - 1] : 0);
                        acc += band;
                    }
                }

                long long center_raw = (long long)row_ptr[c];
                if (center_raw < 0) {
                    center_raw = -center_raw;
                }
                if (center_raw > max_value) {
                    center_raw = max_value;
                }
                int center = (int)center_raw;

                out[r * cols + c] = acc + prime_flag[center];
            }
            continue;
        }

        {
            int c = 0;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = 0;
            int c1 = (cols > 1) ? 1 : 0;

            int acc = 0;
            for (int nr = r0; nr <= r1; ++nr) {
                const int *nbr_ptr = matrix + nr * cols;
                for (int nc = c0; nc <= c1; ++nc) {
                    long long raw = (long long)nbr_ptr[nc];
                    if (raw < 0) {
                        raw = -raw;
                    }
                    if (raw > max_value) {
                        raw = max_value;
                    }

                    int v = (int)raw;
                    int lo = (v >= 12) ? (v - 12) : 0;
                    int band = prime_prefix[v] - (lo > 0 ? prime_prefix[lo - 1] : 0);
                    acc += band;
                }
            }

            long long center_raw = (long long)row_ptr[c];
            if (center_raw < 0) {
                center_raw = -center_raw;
            }
            if (center_raw > max_value) {
                center_raw = max_value;
            }
            int center = (int)center_raw;
            out[r * cols + c] = acc + prime_flag[center];
        }

        int c = 1;
        const int32_t *row_m1 = mat + (r - 1) * cols;
        const int32_t *row_0 = mat + r * cols;
        const int32_t *row_p1 = mat + (r + 1) * cols;

        while (c < cols - 1) {
            int remaining = (cols - 1) - c;
            size_t vl = __riscv_vsetvl_e32m1((size_t)remaining);

            vuint32m1_t vmaxv = __riscv_vmv_v_x_u32m1((uint32_t)max_value, vl);
            vuint32m1_t v13v = __riscv_vmv_v_x_u32m1(13u, vl);

            vint32m1_t v00 = __riscv_vle32_v_i32m1(row_m1 + (c - 1), vl);
            vint32m1_t v01 = __riscv_vle32_v_i32m1(row_m1 + c, vl);
            vint32m1_t v02 = __riscv_vle32_v_i32m1(row_m1 + (c + 1), vl);
            vint32m1_t v10 = __riscv_vle32_v_i32m1(row_0 + (c - 1), vl);
            vint32m1_t v11 = __riscv_vle32_v_i32m1(row_0 + c, vl);
            vint32m1_t v12 = __riscv_vle32_v_i32m1(row_0 + (c + 1), vl);
            vint32m1_t v20 = __riscv_vle32_v_i32m1(row_p1 + (c - 1), vl);
            vint32m1_t v21 = __riscv_vle32_v_i32m1(row_p1 + c, vl);
            vint32m1_t v22 = __riscv_vle32_v_i32m1(row_p1 + (c + 1), vl);

            vint32m1_t vacc = __riscv_vmv_v_x_i32m1(0, vl);
            vuint32m1_t vcenter_mag;

            {
                vint32m1_t vx = v00;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v01;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v02;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v10;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v11;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vcenter_mag = vmag;
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v12;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v20;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v21;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }
            {
                vint32m1_t vx = v22;
                vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vx, 0, vl);
                vuint32m1_t vu = __riscv_vreinterpret_v_i32m1_u32m1(vx);
                vuint32m1_t vmag_neg = __riscv_vrsub_vx_u32m1(vu, 0u, vl);
                vuint32m1_t vmag = __riscv_vmerge_vvm_u32m1(vu, vmag_neg, mneg, vl);
                vbool32_t mle = __riscv_vmsleu_vx_u32m1_b32(vmag, (uint32_t)max_value, vl);
                vmag = __riscv_vmerge_vvm_u32m1(vmaxv, vmag, mle, vl);
                vuint32m1_t idx = __riscv_vsll_vx_u32m1(vmag, 2u, vl);
                vint32m1_t vp = __riscv_vluxei32_v_i32m1(pp, idx, vl);
                vbool32_t mlt13 = __riscv_vmsltu_vx_u32m1_b32(vmag, 13u, vl);
                vuint32m1_t vsafe = __riscv_vmerge_vvm_u32m1(vmag, v13v, mlt13, vl);
                vuint32m1_t vsafe_sub = __riscv_vsub_vx_u32m1(vsafe, 13u, vl);
                vuint32m1_t idx2 = __riscv_vsll_vx_u32m1(vsafe_sub, 2u, vl);
                vint32m1_t vp2 = __riscv_vluxei32_v_i32m1(pp, idx2, vl);
                vint32m1_t vband = __riscv_vsub_vv_i32m1(vp, vp2, vl);
                vacc = __riscv_vadd_vv_i32m1(vacc, vband, vl);
            }

            vuint32m1_t center_idx = __riscv_vsll_vx_u32m1(vcenter_mag, 2u, vl);
            vint32m1_t vcenter_pf = __riscv_vluxei32_v_i32m1(pf, center_idx, vl);
            vint32m1_t voutv = __riscv_vadd_vv_i32m1(vacc, vcenter_pf, vl);

            __riscv_vse32_v_i32m1(out + r * cols + c, voutv, vl);
            c += (int)vl;
        }

        {
            int c_last = cols - 1;
            int r0 = r - 1;
            int r1 = r + 1;
            int c0 = cols - 2;
            int c1 = cols - 1;

            int acc = 0;
            for (int nr = r0; nr <= r1; ++nr) {
                const int *nbr_ptr = matrix + nr * cols;
                for (int nc = c0; nc <= c1; ++nc) {
                    long long raw = (long long)nbr_ptr[nc];
                    if (raw < 0) {
                        raw = -raw;
                    }
                    if (raw > max_value) {
                        raw = max_value;
                    }

                    int v = (int)raw;
                    int lo = (v >= 12) ? (v - 12) : 0;
                    int band = prime_prefix[v] - (lo > 0 ? prime_prefix[lo - 1] : 0);
                    acc += band;
                }
            }

            long long center_raw = (long long)row_ptr[c_last];
            if (center_raw < 0) {
                center_raw = -center_raw;
            }
            if (center_raw > max_value) {
                center_raw = max_value;
            }
            int center = (int)center_raw;
            out[r * cols + c_last] = acc + prime_flag[center];
        }
    }
}
