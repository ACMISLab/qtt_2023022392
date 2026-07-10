/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4461
 * Dataset record id: teacher::codenet_ac0df3d36a54b981_variant_b::grounded_direct_v1
 * sample_id: codenet_ac0df3d36a54b981_variant_b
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
void evaluate_matrix_hits(const int *a, const int *b, int rows, int cols, int *hit, int *blow)
{
    int local_hit = 0;
    int local_blow = 0;

    if (!a || !b || rows <= 0 || cols <= 0) {
        if (hit) {
            *hit = 0;
        }
        if (blow) {
            *blow = 0;
        }
        return;
    }

    for (int bi = 0; bi < rows; bi += 2) {
        int block_h = (bi + 1 < rows) ? 2 : 1;
        for (int bj = 0; bj < cols; bj += 2) {
            int block_w = (bj + 1 < cols) ? 2 : 1;

            for (int di = 0; di < block_h; ++di) {
                int i = bi + di;
                int row_base = i * cols;

                for (int dj = 0; dj < block_w; ++dj) {
                    int j = bj + dj;
                    int idx = row_base + j;
                    int val = a[idx];

                    if (val == b[idx]) {
                        local_hit++;
                        continue;
                    }

                    int found = 0;
                    int r0 = (i > 0) ? (i - 1) : i;
                    int r1 = (i + 1 < rows) ? (i + 1) : i;
                    int c0 = (j > 0) ? (j - 1) : j;
                    int c1 = (j + 1 < cols) ? (j + 1) : j;

                    for (int r = r0; r <= r1 && !found; ++r) {
                        int b_row_base = r * cols;
                        for (int c = c0; c <= c1; ++c) {
                            if (r == i && c == j) {
                                continue;
                            }
                            if (b[b_row_base + c] == val) {
                                found = 1;
                                break;
                            }
                        }
                    }

                    if (found) {
                        local_blow++;
                    }
                }
            }
        }
    }

    if (hit) {
        *hit = local_hit;
    }
    if (blow) {
        *blow = local_blow;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void evaluate_matrix_hits(const int *a, const int *b, int rows, int cols, int *hit, int *blow)
{
    if (!a || !b || rows <= 0 || cols <= 0) {
        if (hit) {
            *hit = 0;
        }
        if (blow) {
            *blow = 0;
        }
        return;
    }

    unsigned int hit_count = 0;
    unsigned int blow_count = 0;

    if (rows < 3 || cols < 3) {
        for (int i = 0; i < rows; ++i) {
            int row_base = i * cols;
            for (int j = 0; j < cols; ++j) {
                int idx = row_base + j;
                int val = a[idx];
                if (val == b[idx]) {
                    hit_count++;
                    continue;
                }

                int found = 0;
                int r0 = (i > 0) ? (i - 1) : i;
                int r1 = (i + 1 < rows) ? (i + 1) : i;
                int c0 = (j > 0) ? (j - 1) : j;
                int c1 = (j + 1 < cols) ? (j + 1) : j;

                for (int r = r0; r <= r1 && !found; ++r) {
                    int b_row_base = r * cols;
                    for (int c = c0; c <= c1; ++c) {
                        if (r == i && c == j) {
                            continue;
                        }
                        if (b[b_row_base + c] == val) {
                            found = 1;
                            break;
                        }
                    }
                }

                if (found) {
                    blow_count++;
                }
            }
        }

        if (hit) {
            *hit = (int)hit_count;
        }
        if (blow) {
            *blow = (int)blow_count;
        }
        return;
    }

    /* Boundary (scalar). */
    {
        int i = 0;
        int row_base = 0;
        for (int j = 0; j < cols; ++j) {
            int idx = row_base + j;
            int val = a[idx];
            if (val == b[idx]) {
                hit_count++;
                continue;
            }

            int found = 0;
            int r0 = i;
            int r1 = i + 1;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;
            for (int r = r0; r <= r1 && !found; ++r) {
                int b_row_base = r * cols;
                for (int c = c0; c <= c1; ++c) {
                    if (r == i && c == j) {
                        continue;
                    }
                    if (b[b_row_base + c] == val) {
                        found = 1;
                        break;
                    }
                }
            }
            if (found) {
                blow_count++;
            }
        }
    }
    {
        int i = rows - 1;
        int row_base = i * cols;
        for (int j = 0; j < cols; ++j) {
            int idx = row_base + j;
            int val = a[idx];
            if (val == b[idx]) {
                hit_count++;
                continue;
            }

            int found = 0;
            int r0 = i - 1;
            int r1 = i;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;
            for (int r = r0; r <= r1 && !found; ++r) {
                int b_row_base = r * cols;
                for (int c = c0; c <= c1; ++c) {
                    if (r == i && c == j) {
                        continue;
                    }
                    if (b[b_row_base + c] == val) {
                        found = 1;
                        break;
                    }
                }
            }
            if (found) {
                blow_count++;
            }
        }
    }
    for (int i = 1; i < rows - 1; ++i) {
        int row_base = i * cols;
        for (int jj = 0; jj < 2; ++jj) {
            int j = (jj == 0) ? 0 : (cols - 1);
            int idx = row_base + j;
            int val = a[idx];
            if (val == b[idx]) {
                hit_count++;
                continue;
            }

            int found = 0;
            int r0 = i - 1;
            int r1 = i + 1;
            int c0 = (j > 0) ? (j - 1) : j;
            int c1 = (j + 1 < cols) ? (j + 1) : j;
            for (int r = r0; r <= r1 && !found; ++r) {
                int b_row_base = r * cols;
                for (int c = c0; c <= c1; ++c) {
                    if (r == i && c == j) {
                        continue;
                    }
                    if (b[b_row_base + c] == val) {
                        found = 1;
                        break;
                    }
                }
            }
            if (found) {
                blow_count++;
            }
        }
    }

    /* Interior (vector). */
    size_t vlmax = __riscv_vsetvlmax_e32m1();
    vuint32m1_t hit_acc = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t blow_acc = __riscv_vmv_v_x_u32m1(0, vlmax);

    for (int i = 1; i < rows - 1; ++i) {
        const int *a_row = a + (ptrdiff_t)i * cols;
        const int *b_row = b + (ptrdiff_t)i * cols;
        const int *b_up = b_row - cols;
        const int *b_dn = b_row + cols;

        int j = 1;
        int j_end = cols - 1;
        while (j < j_end) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(j_end - j));

            vint32m1_t va = __riscv_vle32_v_i32m1((const int32_t *)(a_row + j), vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j), vl);

            vbool32_t hit_m = __riscv_vmseq_vv_i32m1_b32(va, vb, vl);
            vuint32m1_t hit_inc =
                __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1u, hit_m, vl);
            hit_acc = __riscv_vadd_vv_u32m1(hit_acc, hit_inc, vl);

            vint32m1_t b_ul = __riscv_vle32_v_i32m1((const int32_t *)(b_up + j - 1), vl);
            vint32m1_t b_u = __riscv_vle32_v_i32m1((const int32_t *)(b_up + j), vl);
            vint32m1_t b_ur = __riscv_vle32_v_i32m1((const int32_t *)(b_up + j + 1), vl);
            vint32m1_t b_l = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j - 1), vl);
            vint32m1_t b_r = __riscv_vle32_v_i32m1((const int32_t *)(b_row + j + 1), vl);
            vint32m1_t b_dl = __riscv_vle32_v_i32m1((const int32_t *)(b_dn + j - 1), vl);
            vint32m1_t b_d = __riscv_vle32_v_i32m1((const int32_t *)(b_dn + j), vl);
            vint32m1_t b_dr = __riscv_vle32_v_i32m1((const int32_t *)(b_dn + j + 1), vl);

            vbool32_t found = __riscv_vmseq_vv_i32m1_b32(va, b_ul, vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va, b_u, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va, b_ur, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va, b_l, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va, b_r, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va, b_dl, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va, b_d, vl), vl);
            found = __riscv_vmor_mm_b32(found, __riscv_vmseq_vv_i32m1_b32(va, b_dr, vl), vl);

            vbool32_t miss_m = __riscv_vmsne_vv_i32m1_b32(va, vb, vl);
            vbool32_t blow_m = __riscv_vmand_mm_b32(found, miss_m, vl);

            vuint32m1_t blow_inc =
                __riscv_vmerge_vxm_u32m1(__riscv_vmv_v_x_u32m1(0, vl), 1u, blow_m, vl);
            blow_acc = __riscv_vadd_vv_u32m1(blow_acc, blow_inc, vl);

            j += (int)vl;
        }
    }

    __riscv_vsetvl_e32m1(vlmax);
    vuint32m1_t hit_red =
        __riscv_vredsum_vs_u32m1_u32m1(hit_acc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    vuint32m1_t blow_red =
        __riscv_vredsum_vs_u32m1_u32m1(blow_acc, __riscv_vmv_v_x_u32m1(0, vlmax), vlmax);
    hit_count += (unsigned int)__riscv_vmv_x_s_u32m1_u32(hit_red);
    blow_count += (unsigned int)__riscv_vmv_x_s_u32m1_u32(blow_red);

    if (hit) {
        *hit = (int)hit_count;
    }
    if (blow) {
        *blow = (int)blow_count;
    }
}
