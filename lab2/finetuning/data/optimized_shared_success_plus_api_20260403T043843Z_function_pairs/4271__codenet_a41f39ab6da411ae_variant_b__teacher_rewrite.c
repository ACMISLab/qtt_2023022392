/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4271
 * Dataset record id: teacher::codenet_a41f39ab6da411ae_variant_b::grounded_direct_v1
 * sample_id: codenet_a41f39ab6da411ae_variant_b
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
int neighborhood_overlap_score(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b, int *out, int stride_out) {
    int total = 0;
    const int block = 4;

    for (int bi = 0; bi < rows; bi += block) {
        int i_end = bi + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int j_end = bj + block;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                for (int j = bj; j < j_end; ++j) {
                    int center = a[i * stride_a + j];
                    int local = 0;

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if ((unsigned)ni >= (unsigned)rows) {
                            continue;
                        }
                        for (int dj = -1; dj <= 1; ++dj) {
                            int nj = j + dj;
                            if ((unsigned)nj >= (unsigned)cols) {
                                continue;
                            }

                            int v = b[ni * stride_b + nj];
                            if (v == center) {
                                local += 2;
                            } else {
                                int diff = center - v;
                                if (diff < 0) {
                                    diff = -diff;
                                }
                                if (diff <= 2) {
                                    local += 1;
                                }
                            }
                        }
                    }

                    out[i * stride_out + j] = local;
                    total += local;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int neighborhood_overlap_score(const int *a, const int *b, int rows, int cols, int stride_a, int stride_b, int *out, int stride_out)
{
    int total = 0;
    const int block = 4;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)block);
    vint32m1_t vtotal = __riscv_vmv_v_x_i32m1(0, vlmax);

    for (int bi = 0; bi < rows; bi += block) {
        int i_end = bi + block;
        if (i_end > rows) {
            i_end = rows;
        }

        for (int bj = 0; bj < cols; bj += block) {
            int j_end = bj + block;
            if (j_end > cols) {
                j_end = cols;
            }

            for (int i = bi; i < i_end; ++i) {
                int j = bj;
                while (j < j_end) {
                    if (cols < 3 || j == 0 || j == cols - 1) {
                        int center = a[(ptrdiff_t)i * stride_a + j];
                        int local = 0;

                        for (int di = -1; di <= 1; ++di) {
                            int ni = i + di;
                            if ((unsigned)ni >= (unsigned)rows) {
                                continue;
                            }
                            for (int dj = -1; dj <= 1; ++dj) {
                                int nj = j + dj;
                                if ((unsigned)nj >= (unsigned)cols) {
                                    continue;
                                }
                                int v = b[(ptrdiff_t)ni * stride_b + nj];
                                if (v == center) {
                                    local += 2;
                                } else {
                                    int diff = center - v;
                                    if (diff < 0) diff = -diff;
                                    if (diff <= 2) local += 1;
                                }
                            }
                        }

                        out[(ptrdiff_t)i * stride_out + j] = local;
                        total += local;
                        ++j;
                        continue;
                    }

                    int max_len = j_end - j;
                    int interior_rem = (cols - 1) - j;
                    if (max_len > interior_rem) {
                        max_len = interior_rem;
                    }
                    size_t vl = __riscv_vsetvl_e32m1((size_t)max_len);

                    const int *ap = a + (ptrdiff_t)i * stride_a + j;
                    vint32m1_t vcenter = __riscv_vle32_v_i32m1(ap, vl);
                    vint32m1_t vlocal = __riscv_vmv_v_x_i32m1(0, vl);

                    for (int di = -1; di <= 1; ++di) {
                        int ni = i + di;
                        if ((unsigned)ni >= (unsigned)rows) {
                            continue;
                        }
                        const int *brow = b + (ptrdiff_t)ni * stride_b + j;

                        for (int dj = -1; dj <= 1; ++dj) {
                            vint32m1_t vnb = __riscv_vle32_v_i32m1(brow + dj, vl);
                            vbool32_t meq = __riscv_vmseq_vv_i32m1_b32(vnb, vcenter, vl);
                            vlocal = __riscv_vadd_vx_i32m1_m(meq, vlocal, 2, vl);

                            vbool32_t mneq = __riscv_vmsne_vv_i32m1_b32(vnb, vcenter, vl);
                            vint32m1_t vdiff = __riscv_vsub_vv_i32m1(vcenter, vnb, vl);
                            vbool32_t mneg = __riscv_vmslt_vx_i32m1_b32(vdiff, 0, vl);
                            vint32m1_t vneg = __riscv_vneg_v_i32m1(vdiff, vl);
                            vint32m1_t vabs = __riscv_vmerge_vvm_i32m1(vdiff, vneg, mneg, vl);
                            vbool32_t mle = __riscv_vmsle_vx_i32m1_b32(vabs, 2, vl);
                            vbool32_t mnear = __riscv_vmand_mm_b32(mle, mneq, vl);
                            vlocal = __riscv_vadd_vx_i32m1_m(mnear, vlocal, 1, vl);
                        }
                    }

                    __riscv_vse32_v_i32m1(out + (ptrdiff_t)i * stride_out + j, vlocal, vl);
                    vtotal = __riscv_vadd_vv_i32m1(vtotal, vlocal, vl);
                    j += (int)vl;
                }
            }
        }
    }

    vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    vint32m1_t vsum = __riscv_vredsum_vs_i32m1_i32m1(vtotal, vzero, vlmax);
    int interior_sum = 0;
    __riscv_vse32_v_i32m1(&interior_sum, vsum, 1);
    total += interior_sum;

    return total;
}
