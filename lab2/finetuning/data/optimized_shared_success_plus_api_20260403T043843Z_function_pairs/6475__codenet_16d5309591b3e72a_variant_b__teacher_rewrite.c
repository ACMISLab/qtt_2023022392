/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6475
 * Dataset record id: teacher::codenet_16d5309591b3e72a_variant_b::invalid_symbol_blacklist_retry_v1
 * sample_id: codenet_16d5309591b3e72a_variant_b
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
void accumulate_prime_neighborhood_3x3(const int *matrix, int rows, int cols,
                                       const int *prime_nums, int prime_count,
                                       int *out)
{
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int nr = r + dr;
                if (nr < 0 || nr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if (nc < 0 || nc >= cols) {
                        continue;
                    }

                    int x = matrix[nr * cols + nc];
                    if (x < 2) {
                        continue;
                    }

                    int is_prime = 1;
                    for (int i = 0; i < prime_count; ++i) {
                        int p = prime_nums[i];
                        if (p < 2) {
                            continue;
                        }
                        if (p > x / p) {
                            break;
                        }
                        if (x % p == 0) {
                            is_prime = 0;
                            break;
                        }
                    }

                    if (is_prime) {
                        sum += x;
                    }
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighborhood_3x3(const int *matrix, int rows, int cols, const int *prime_nums, int prime_count, int *out)
{
    if (rows <= 0 || cols <= 0) {
        return;
    }

    int prev_buf[cols];
    int cur_buf[cols];
    int next_buf[cols];

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev_buf + c, vz, vl);
        c += (int)vl;
    }

    for (int which = 0; which < 2; ++which) {
        int r = which;
        int *dst = (which == 0) ? cur_buf : next_buf;
        if (r >= rows) {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(dst + c, vz, vl);
                c += (int)vl;
            }
            continue;
        }
        const int *src = matrix + (ptrdiff_t)r * (ptrdiff_t)cols;

        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);

            vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vflag = __riscv_vmerge_vvm_i32m1(vz, vone, mge2, vl);
            vint32m1_t valive = vflag;

            for (int i = 0; i < prime_count; ++i) {
                vbool32_t malive = __riscv_vmsne_vx_i32m1_b32(valive, 0, vl);
                if (__riscv_vcpop_m_b32(malive, vl) == 0) {
                    break;
                }

                int p = prime_nums[i];
                if (p < 2) {
                    continue;
                }

                vint32m1_t vq = __riscv_vdiv_vx_i32m1(vx, p, vl);
                vbool32_t mstop = __riscv_vmslt_vx_i32m1_b32(vq, p, vl);
                mstop = __riscv_vmand_mm_b32(mstop, malive, vl);
                if (__riscv_vcpop_m_b32(mstop, vl) != 0) {
                    valive = __riscv_vmerge_vvm_i32m1(valive, vz, mstop, vl);
                    malive = __riscv_vmsne_vx_i32m1_b32(valive, 0, vl);
                    if (__riscv_vcpop_m_b32(malive, vl) == 0) {
                        break;
                    }
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, p, vl);
                vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                mdiv = __riscv_vmand_mm_b32(mdiv, malive, vl);
                if (__riscv_vcpop_m_b32(mdiv, vl) != 0) {
                    vflag = __riscv_vmerge_vvm_i32m1(vflag, vz, mdiv, vl);
                    valive = __riscv_vmerge_vvm_i32m1(valive, vz, mdiv, vl);
                }
            }

            vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vz, vx, mprime, vl);
            __riscv_vse32_v_i32m1((int32_t *)(dst + c), vout, vl);

            c += (int)vl;
        }
    }

    int *p_prev = prev_buf;
    int *p_cur = cur_buf;
    int *p_next = next_buf;

    for (int r = 0; r < rows; ++r) {
        int *out_row = out + (ptrdiff_t)r * (ptrdiff_t)cols;

        if (cols < 3) {
            for (int c = 0; c < cols; ++c) {
                int sum = 0;
                for (int dc = -1; dc <= 1; ++dc) {
                    int nc = c + dc;
                    if ((unsigned)nc >= (unsigned)cols) {
                        continue;
                    }
                    sum += p_prev[nc] + p_cur[nc] + p_next[nc];
                }
                out_row[c] = sum;
            }
        } else {
            out_row[0] = p_prev[0] + p_prev[1] + p_cur[0] + p_cur[1] + p_next[0] + p_next[1];

            int interior = cols - 2;
            size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
            for (int i = 0; i < interior; ) {
                size_t vl = ((size_t)(interior - i) >= vlmax) ? vlmax : __riscv_vsetvl_e32m1((size_t)(interior - i));
                int c = 1 + i;

                vint32m1_t v00 = __riscv_vle32_v_i32m1((const int32_t *)(p_prev + c - 1), vl);
                vint32m1_t v01 = __riscv_vle32_v_i32m1((const int32_t *)(p_prev + c), vl);
                vint32m1_t v02 = __riscv_vle32_v_i32m1((const int32_t *)(p_prev + c + 1), vl);
                vint32m1_t v10 = __riscv_vle32_v_i32m1((const int32_t *)(p_cur + c - 1), vl);
                vint32m1_t v11 = __riscv_vle32_v_i32m1((const int32_t *)(p_cur + c), vl);
                vint32m1_t v12 = __riscv_vle32_v_i32m1((const int32_t *)(p_cur + c + 1), vl);
                vint32m1_t v20 = __riscv_vle32_v_i32m1((const int32_t *)(p_next + c - 1), vl);
                vint32m1_t v21 = __riscv_vle32_v_i32m1((const int32_t *)(p_next + c), vl);
                vint32m1_t v22 = __riscv_vle32_v_i32m1((const int32_t *)(p_next + c + 1), vl);

                vint32m1_t vsum = __riscv_vadd_vv_i32m1(v00, v01, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v02, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v10, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v11, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v12, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v20, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v21, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, v22, vl);

                __riscv_vse32_v_i32m1((int32_t *)(out_row + c), vsum, vl);
                i += (int)vl;
            }

            out_row[cols - 1] = p_prev[cols - 2] + p_prev[cols - 1] + p_cur[cols - 2] + p_cur[cols - 1] + p_next[cols - 2] + p_next[cols - 1];
        }

        int *tmp = p_prev;
        p_prev = p_cur;
        p_cur = p_next;
        p_next = tmp;

        int nr = r + 2;
        if (nr >= rows) {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(p_next + c, vz, vl);
                c += (int)vl;
            }
            continue;
        }

        const int *src = matrix + (ptrdiff_t)nr * (ptrdiff_t)cols;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vx = __riscv_vle32_v_i32m1((const int32_t *)(src + c), vl);

            vbool32_t mge2 = __riscv_vmsge_vx_i32m1_b32(vx, 2, vl);
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vone = __riscv_vmv_v_x_i32m1(1, vl);
            vint32m1_t vflag = __riscv_vmerge_vvm_i32m1(vz, vone, mge2, vl);
            vint32m1_t valive = vflag;

            for (int i = 0; i < prime_count; ++i) {
                vbool32_t malive = __riscv_vmsne_vx_i32m1_b32(valive, 0, vl);
                if (__riscv_vcpop_m_b32(malive, vl) == 0) {
                    break;
                }

                int p = prime_nums[i];
                if (p < 2) {
                    continue;
                }

                vint32m1_t vq = __riscv_vdiv_vx_i32m1(vx, p, vl);
                vbool32_t mstop = __riscv_vmslt_vx_i32m1_b32(vq, p, vl);
                mstop = __riscv_vmand_mm_b32(mstop, malive, vl);
                if (__riscv_vcpop_m_b32(mstop, vl) != 0) {
                    valive = __riscv_vmerge_vvm_i32m1(valive, vz, mstop, vl);
                    malive = __riscv_vmsne_vx_i32m1_b32(valive, 0, vl);
                    if (__riscv_vcpop_m_b32(malive, vl) == 0) {
                        break;
                    }
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vx, p, vl);
                vbool32_t mdiv = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                mdiv = __riscv_vmand_mm_b32(mdiv, malive, vl);
                if (__riscv_vcpop_m_b32(mdiv, vl) != 0) {
                    vflag = __riscv_vmerge_vvm_i32m1(vflag, vz, mdiv, vl);
                    valive = __riscv_vmerge_vvm_i32m1(valive, vz, mdiv, vl);
                }
            }

            vbool32_t mprime = __riscv_vmsne_vx_i32m1_b32(vflag, 0, vl);
            vint32m1_t vout = __riscv_vmerge_vvm_i32m1(vz, vx, mprime, vl);
            __riscv_vse32_v_i32m1((int32_t *)(p_next + c), vout, vl);
            c += (int)vl;
        }
    }
}
