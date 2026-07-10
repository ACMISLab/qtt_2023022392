/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6480
 * Dataset record id: teacher::codenet_17418e72601a1e49_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_17418e72601a1e49_variant_b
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
void score_matrix_pattern(int rows, int cols, const int ref[rows][cols], const int cand[rows][cols], int *hit, int *near) {
    int local_hit = 0;
    int local_near = 0;

    for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < cols; ++j) {
            int v = cand[i][j];
            if (v == ref[i][j]) {
                local_hit++;
                continue;
            }

            int found = 0;
            int r0 = (i > 0) ? (i - 1) : i;
            int r1 = (i + 1 < rows) ? (i + 1) : i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;

            for (int r = r0; r <= r1 && !found; ++r) {
                for (int c = c0; c <= c1; ++c) {
                    if (r == i && c == j) {
                        continue;
                    }
                    if (ref[r][c] == v) {
                        found = 1;
                        break;
                    }
                }
            }

            if (!found) {
                int br = (i / 2) * 2;
                int bc = (j / 2) * 2;
                int br_end = (br + 2 < rows) ? (br + 2) : rows;
                int bc_end = (bc + 2 < cols) ? (bc + 2) : cols;

                for (int r = br; r < br_end && !found; ++r) {
                    for (int c = bc; c < bc_end; ++c) {
                        if (ref[r][c] == v) {
                            found = 1;
                            break;
                        }
                    }
                }
            }

            if (found) {
                local_near++;
            }
        }
    }

    if (hit) {
        *hit = local_hit;
    }
    if (near) {
        *near = local_near;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void score_matrix_pattern(int rows, int cols, const int ref[rows][cols], const int cand[rows][cols], int *hit, int *near)
{
    int local_hit = 0;
    int local_near = 0;

    if (rows > 0 && cols > 0) {
        size_t vlmax = __riscv_vsetvlmax_e32m1();
        vint32m1_t acc_hit = __riscv_vmv_v_x_i32m1(0, vlmax);
        vint32m1_t acc_near = __riscv_vmv_v_x_i32m1(0, vlmax);

        for (int i = 0; i < rows; ++i) {
            if (cols <= 2) {
                for (int j = 0; j < cols; ++j) {
                    int v = cand[i][j];
                    if (v == ref[i][j]) {
                        local_hit++;
                        continue;
                    }

                    int found = 0;
                    int r0 = (i > 0) ? (i - 1) : i;
                    int r1 = (i + 1 < rows) ? (i + 1) : i;
                    int c0 = (j > 0) ? (j - 1) : j;
                    int c1 = (j + 1 < cols) ? (j + 1) : j;

                    for (int r = r0; r <= r1 && !found; ++r) {
                        for (int c = c0; c <= c1; ++c) {
                            if (r == i && c == j) {
                                continue;
                            }
                            if (ref[r][c] == v) {
                                found = 1;
                                break;
                            }
                        }
                    }

                    if (!found) {
                        int br = (i / 2) * 2;
                        int bc = (j / 2) * 2;
                        int br_end = (br + 2 < rows) ? (br + 2) : rows;
                        int bc_end = (bc + 2 < cols) ? (bc + 2) : cols;

                        for (int r = br; r < br_end && !found; ++r) {
                            for (int c = bc; c < bc_end; ++c) {
                                if (ref[r][c] == v) {
                                    found = 1;
                                    break;
                                }
                            }
                        }
                    }

                    if (found) {
                        local_near++;
                    }
                }
                continue;
            }

            {
                int j = 0;
                for (; j < cols; j += (cols - 1)) {
                    int v = cand[i][j];
                    if (v == ref[i][j]) {
                        local_hit++;
                        continue;
                    }

                    int found = 0;
                    int r0 = (i > 0) ? (i - 1) : i;
                    int r1 = (i + 1 < rows) ? (i + 1) : i;
                    int c0 = (j > 0) ? (j - 1) : j;
                    int c1 = (j + 1 < cols) ? (j + 1) : j;

                    for (int r = r0; r <= r1 && !found; ++r) {
                        for (int c = c0; c <= c1; ++c) {
                            if (r == i && c == j) {
                                continue;
                            }
                            if (ref[r][c] == v) {
                                found = 1;
                                break;
                            }
                        }
                    }

                    if (!found) {
                        int br = (i / 2) * 2;
                        int bc = (j / 2) * 2;
                        int br_end = (br + 2 < rows) ? (br + 2) : rows;
                        int bc_end = (bc + 2 < cols) ? (bc + 2) : cols;

                        for (int r = br; r < br_end && !found; ++r) {
                            for (int c = bc; c < bc_end; ++c) {
                                if (ref[r][c] == v) {
                                    found = 1;
                                    break;
                                }
                            }
                        }
                    }

                    if (found) {
                        local_near++;
                    }

                    if (cols - 1 == 0) {
                        break;
                    }
                }
            }

            const int *r_up = (i > 0) ? ref[i - 1] : ref[i];
            const int *r_mid = ref[i];
            const int *r_dn = (i + 1 < rows) ? ref[i + 1] : ref[i];

            int br = (i / 2) * 2;
            const int *br0 = ref[br];
            const int *br1 = (br + 1 < rows) ? ref[br + 1] : ref[br];

            for (int j = 1; j < cols - 1;) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)((cols - 1) - j));

                vint32m1_t v = __riscv_vle32_v_i32m1(&cand[i][j], vl);
                vint32m1_t mid = __riscv_vle32_v_i32m1(&r_mid[j], vl);

                vbool32_t hit_m = __riscv_vmseq_vv_i32m1_b32(v, mid, vl);
                vbool32_t need_m = __riscv_vmnot_m_b32(hit_m, vl);

                vbool32_t found_m = __riscv_vmclr_m_b32(vl);

                {
                    vint32m1_t up_l = __riscv_vle32_v_i32m1(&r_up[j - 1], vl);
                    vint32m1_t up_c = __riscv_vle32_v_i32m1(&r_up[j], vl);
                    vint32m1_t up_r = __riscv_vle32_v_i32m1(&r_up[j + 1], vl);
                    vint32m1_t md_l = __riscv_vle32_v_i32m1(&r_mid[j - 1], vl);
                    vint32m1_t md_r = __riscv_vle32_v_i32m1(&r_mid[j + 1], vl);
                    vint32m1_t dn_l = __riscv_vle32_v_i32m1(&r_dn[j - 1], vl);
                    vint32m1_t dn_c = __riscv_vle32_v_i32m1(&r_dn[j], vl);
                    vint32m1_t dn_r = __riscv_vle32_v_i32m1(&r_dn[j + 1], vl);

                    vbool32_t m;

                    m = __riscv_vmseq_vv_i32m1_b32(v, up_l, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, up_c, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, up_r, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);

                    m = __riscv_vmseq_vv_i32m1_b32(v, md_l, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, md_r, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);

                    m = __riscv_vmseq_vv_i32m1_b32(v, dn_l, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, dn_c, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, dn_r, vl);
                    found_m = __riscv_vmor_mm_b32(found_m, m, vl);
                }

                found_m = __riscv_vmandn_mm_b32(found_m, hit_m, vl);
                vbool32_t need2_m = __riscv_vmandn_mm_b32(need_m, found_m, vl);

                vbool32_t found2_m = __riscv_vmclr_m_b32(vl);
                {
                    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
                    vuint32m1_t col = __riscv_vadd_vx_u32m1(vid, (uint32_t)j, vl);
                    vuint32m1_t bc = __riscv_vand_vx_u32m1(col, 0xfffffffeu, vl);
                    vuint32m1_t offs = __riscv_vmul_vx_u32m1(bc, 4u, vl);
                    vuint32m1_t offs1 = __riscv_vadd_vx_u32m1(offs, 4u, vl);

                    vint32m1_t b00 = __riscv_vloxei32_v_i32m1(br0, offs, vl);
                    vint32m1_t b01 = __riscv_vloxei32_v_i32m1(br0, offs1, vl);
                    vint32m1_t b10 = __riscv_vloxei32_v_i32m1(br1, offs, vl);
                    vint32m1_t b11 = __riscv_vloxei32_v_i32m1(br1, offs1, vl);

                    vbool32_t m;
                    m = __riscv_vmseq_vv_i32m1_b32(v, b00, vl);
                    found2_m = __riscv_vmor_mm_b32(found2_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, b01, vl);
                    found2_m = __riscv_vmor_mm_b32(found2_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, b10, vl);
                    found2_m = __riscv_vmor_mm_b32(found2_m, m, vl);
                    m = __riscv_vmseq_vv_i32m1_b32(v, b11, vl);
                    found2_m = __riscv_vmor_mm_b32(found2_m, m, vl);
                }

                found2_m = __riscv_vmand_mm_b32(found2_m, need2_m, vl);
                vbool32_t near_m = __riscv_vmor_mm_b32(found_m, found2_m, vl);
                near_m = __riscv_vmand_mm_b32(near_m, need_m, vl);

                vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t hit_add = __riscv_vmerge_vxm_i32m1(z, 1, hit_m, vl);
                vint32m1_t near_add = __riscv_vmerge_vxm_i32m1(z, 1, near_m, vl);

                acc_hit = __riscv_vadd_vv_i32m1(acc_hit, hit_add, vl);
                acc_near = __riscv_vadd_vv_i32m1(acc_near, near_add, vl);

                j += (int)vl;
            }
        }

        {
            size_t vl = vlmax;
            vint32m1_t zero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t r0 = __riscv_vredsum_vs_i32m1_i32m1(acc_hit, zero, vl);
            vint32m1_t r1 = __riscv_vredsum_vs_i32m1_i32m1(acc_near, zero, vl);
            local_hit += __riscv_vmv_x_s_i32m1_i32(r0);
            local_near += __riscv_vmv_x_s_i32m1_i32(r1);
        }
    }

    if (hit) {
        *hit = local_hit;
    }
    if (near) {
        *near = local_near;
    }
}
