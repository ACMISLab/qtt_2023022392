/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5367
 * Dataset record id: teacher::codenet_d597c8d1562ad262_variant_b::grounded_direct_v1
 * sample_id: codenet_d597c8d1562ad262_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: cpp_corpus_thealgorithms_fission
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
long long accumulate_blocked_upper_cost(const int *adj, int size, int stride, int inf_value, int block)
{
    if (adj == 0 || size <= 1 || stride <= 0) {
        return 0;
    }
    if (block <= 0) {
        block = 8;
    }

    long long total = 0;
    for (int bi = 0; bi < size; bi += block) {
        int i_end = bi + block;
        if (i_end > size) {
            i_end = size;
        }

        for (int bj = bi; bj < size; bj += block) {
            int j_end = bj + block;
            if (j_end > size) {
                j_end = size;
            }

            for (int i = bi; i < i_end; ++i) {
                int j_start = bj;
                if (bj == bi && j_start < i + 1) {
                    j_start = i + 1;
                }

                for (int j = j_start; j < j_end; ++j) {
                    int w = adj[i * stride + j];
                    if (w >= inf_value) {
                        continue;
                    }

                    long long local = (long long)w;

                    if (j + 1 < size) {
                        int right = adj[i * stride + (j + 1)];
                        if (right < inf_value) {
                            local += (long long)right / 2;
                        }
                    }

                    if (i + 1 < size) {
                        int down = adj[(i + 1) * stride + j];
                        if (down < inf_value) {
                            local += (long long)down / 2;
                        }
                    }

                    if (i > 0 && j > 0) {
                        int diag = adj[(i - 1) * stride + (j - 1)];
                        if (diag < inf_value) {
                            local -= (long long)diag / 4;
                        }
                    }

                    total += local;
                }
            }
        }
    }

    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long accumulate_blocked_upper_cost(const int *adj, int size, int stride, int inf_value, int block)
{
    if (adj == 0 || size <= 1 || stride <= 0) {
        return 0;
    }
    if (block <= 0) {
        block = 8;
    }

    long long total = 0;
    for (int bi = 0; bi < size; bi += block) {
        int i_end = bi + block;
        if (i_end > size) {
            i_end = size;
        }

        for (int bj = bi; bj < size; bj += block) {
            int j_end = bj + block;
            if (j_end > size) {
                j_end = size;
            }

            for (int i = bi; i < i_end; ++i) {
                int j_start = bj;
                if (bj == bi && j_start < i + 1) {
                    j_start = i + 1;
                }
                if (j_start >= j_end) {
                    continue;
                }

                const int *row = adj + (ptrdiff_t)i * (ptrdiff_t)stride;
                const int *row_down = (i + 1 < size) ? (adj + (ptrdiff_t)(i + 1) * (ptrdiff_t)stride) : 0;
                const int *row_diag = (i > 0) ? (adj + (ptrdiff_t)(i - 1) * (ptrdiff_t)stride) : 0;

                int vec_begin = j_start;
                if (vec_begin < 1) {
                    vec_begin = 1;
                }
                int vec_end = j_end;
                if (vec_end > size - 1) {
                    vec_end = size - 1;
                }

                int j = j_start;
                for (; j < j_end && j < vec_begin; ++j) {
                    int w = row[j];
                    if (w >= inf_value) {
                        continue;
                    }

                    long long local = (long long)w;

                    if (j + 1 < size) {
                        int right = row[j + 1];
                        if (right < inf_value) {
                            local += (long long)right / 2;
                        }
                    }

                    if (row_down != 0) {
                        int down = row_down[j];
                        if (down < inf_value) {
                            local += (long long)down / 2;
                        }
                    }

                    if (row_diag != 0 && j > 0) {
                        int diag = row_diag[j - 1];
                        if (diag < inf_value) {
                            local -= (long long)diag / 4;
                        }
                    }

                    total += local;
                }

                if (j < vec_end) {
                    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
                    vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vlmax);

                    while (j < vec_end) {
                        const size_t vl = __riscv_vsetvl_e32m1((size_t)(vec_end - j));

                        const vint32m1_t vw = __riscv_vle32_v_i32m1(row + j, vl);
                        const vbool32_t mask_w = __riscv_vmslt_vx_i32m1_b32(vw, inf_value, vl);

                        vint64m2_t vlocal64 = __riscv_vsext_vf2_i64m2(vw, vl);

                        const vint32m1_t vright = __riscv_vle32_v_i32m1(row + j + 1, vl);
                        vbool32_t mask_right = __riscv_vmslt_vx_i32m1_b32(vright, inf_value, vl);
                        mask_right = __riscv_vmand_mm_b32(mask_right, mask_w, vl);

                        vint32m1_t vhalf_right = __riscv_vsra_vx_i32m1(vright, 1, vl);
                        const vbool32_t vright_neg = __riscv_vmslt_vx_i32m1_b32(vright, 0, vl);
                        const vint32m1_t vright_rem = __riscv_vand_vx_i32m1(vright, 1, vl);
                        const vbool32_t vright_hasrem = __riscv_vmsne_vx_i32m1_b32(vright_rem, 0, vl);
                        const vbool32_t vright_fix = __riscv_vmand_mm_b32(vright_neg, vright_hasrem, vl);
                        vhalf_right = __riscv_vadd_vx_i32m1_m(vright_fix, vhalf_right, 1, vl);

                        const vint64m2_t vhalf_right64 = __riscv_vsext_vf2_i64m2(vhalf_right, vl);
                        vlocal64 = __riscv_vadd_vv_i64m2_m(mask_right, vlocal64, vhalf_right64, vl);

                        if (row_down != 0) {
                            const vint32m1_t vdown = __riscv_vle32_v_i32m1(row_down + j, vl);
                            vbool32_t mask_down = __riscv_vmslt_vx_i32m1_b32(vdown, inf_value, vl);
                            mask_down = __riscv_vmand_mm_b32(mask_down, mask_w, vl);

                            vint32m1_t vhalf_down = __riscv_vsra_vx_i32m1(vdown, 1, vl);
                            const vbool32_t vdown_neg = __riscv_vmslt_vx_i32m1_b32(vdown, 0, vl);
                            const vint32m1_t vdown_rem = __riscv_vand_vx_i32m1(vdown, 1, vl);
                            const vbool32_t vdown_hasrem = __riscv_vmsne_vx_i32m1_b32(vdown_rem, 0, vl);
                            const vbool32_t vdown_fix = __riscv_vmand_mm_b32(vdown_neg, vdown_hasrem, vl);
                            vhalf_down = __riscv_vadd_vx_i32m1_m(vdown_fix, vhalf_down, 1, vl);

                            const vint64m2_t vhalf_down64 = __riscv_vsext_vf2_i64m2(vhalf_down, vl);
                            vlocal64 = __riscv_vadd_vv_i64m2_m(mask_down, vlocal64, vhalf_down64, vl);
                        }

                        if (row_diag != 0) {
                            const vint32m1_t vdiag = __riscv_vle32_v_i32m1(row_diag + j - 1, vl);
                            vbool32_t mask_diag = __riscv_vmslt_vx_i32m1_b32(vdiag, inf_value, vl);
                            mask_diag = __riscv_vmand_mm_b32(mask_diag, mask_w, vl);

                            vint32m1_t vquarter_diag = __riscv_vsra_vx_i32m1(vdiag, 2, vl);
                            const vbool32_t vdiag_neg = __riscv_vmslt_vx_i32m1_b32(vdiag, 0, vl);
                            const vint32m1_t vdiag_rem = __riscv_vand_vx_i32m1(vdiag, 3, vl);
                            const vbool32_t vdiag_hasrem = __riscv_vmsne_vx_i32m1_b32(vdiag_rem, 0, vl);
                            const vbool32_t vdiag_fix = __riscv_vmand_mm_b32(vdiag_neg, vdiag_hasrem, vl);
                            vquarter_diag = __riscv_vadd_vx_i32m1_m(vdiag_fix, vquarter_diag, 1, vl);

                            const vint64m2_t vquarter_diag64 = __riscv_vsext_vf2_i64m2(vquarter_diag, vl);
                            vlocal64 = __riscv_vsub_vv_i64m2_m(mask_diag, vlocal64, vquarter_diag64, vl);
                        }

                        vacc = __riscv_vadd_vv_i64m2_m(mask_w, vacc, vlocal64, vl);
                        j += (int)vl;
                    }

                    const vint64m1_t vzero64 = __riscv_vmv_v_x_i64m1(0, 1);
                    const vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero64, vlmax);
                    int64_t partial = 0;
                    __riscv_vse64_v_i64m1(&partial, vred, 1);
                    total += (long long)partial;
                }

                for (; j < j_end; ++j) {
                    int w = row[j];
                    if (w >= inf_value) {
                        continue;
                    }

                    long long local = (long long)w;

                    if (j + 1 < size) {
                        int right = row[j + 1];
                        if (right < inf_value) {
                            local += (long long)right / 2;
                        }
                    }

                    if (row_down != 0) {
                        int down = row_down[j];
                        if (down < inf_value) {
                            local += (long long)down / 2;
                        }
                    }

                    if (row_diag != 0 && j > 0) {
                        int diag = row_diag[j - 1];
                        if (diag < inf_value) {
                            local -= (long long)diag / 4;
                        }
                    }

                    total += local;
                }
            }
        }
    }

    return total;
}
