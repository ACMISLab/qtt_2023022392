/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4056
 * Dataset record id: teacher::codenet_9c24fa38534320cd_variant_b::grounded_direct_v1
 * sample_id: codenet_9c24fa38534320cd_variant_b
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
void accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *output) {
    if (!matrix || !output || rows <= 0 || cols <= 0) {
        return;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int prime_count = 0;

            for (int dr = -1; dr <= 1; ++dr) {
                int rr = r + dr;
                if (rr < 0 || rr >= rows) {
                    continue;
                }

                for (int dc = -1; dc <= 1; ++dc) {
                    int cc = c + dc;
                    if (cc < 0 || cc >= cols) {
                        continue;
                    }

                    int n = matrix[rr * cols + cc];
                    int is_prime = (n >= 2);

                    for (int d = 2; is_prime && d * d <= n; ++d) {
                        if (n % d == 0) {
                            is_prime = 0;
                        }
                    }

                    prime_count += is_prime;
                }
            }

            output[r * cols + c] = prime_count;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighborhood(const int *matrix, int rows, int cols, int *output)
{
    if (!matrix || !output || rows <= 0 || cols <= 0) {
        return;
    }

    int prev_buf[cols];
    int cur_buf[cols];
    int next_buf[cols];

    for (int c = 0; c < cols; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
        vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
        __riscv_vse32_v_i32m1(prev_buf + c, vzero, vl);
        c += (int)vl;
    }

    int *prev = prev_buf;
    int *cur = cur_buf;
    int *next = next_buf;

    {
        const int *row_in = matrix;
        int *row_out = cur;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vn = __riscv_vle32_v_i32m1(row_in + c, vl);

            vbool32_t mprime = __riscv_vmsge_vx_i32m1_b32(vn, 2, vl);
            for (int d = 2;; ++d) {
                vint32m1_t vq = __riscv_vdiv_vx_i32m1(vn, d, vl);
                vbool32_t mbound = __riscv_vmsge_vx_i32m1_b32(vq, d, vl);
                vbool32_t mactive = __riscv_vmand_mm_b32(mprime, mbound, vl);
                if (__riscv_vcpop_m_b32(mactive, vl) == 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vn, d, vl);
                vbool32_t mdiv0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t mdiv = __riscv_vmand_mm_b32(mdiv0, mactive, vl);
                mprime = __riscv_vmand_mm_b32(mprime, __riscv_vmnot_m_b32(mdiv, vl), vl);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, mprime, vl);
            __riscv_vse32_v_i32m1(row_out + c, vflags, vl);

            c += (int)vl;
        }
    }

    if (rows > 1) {
        const int *row_in = matrix + cols;
        int *row_out = next;
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vn = __riscv_vle32_v_i32m1(row_in + c, vl);

            vbool32_t mprime = __riscv_vmsge_vx_i32m1_b32(vn, 2, vl);
            for (int d = 2;; ++d) {
                vint32m1_t vq = __riscv_vdiv_vx_i32m1(vn, d, vl);
                vbool32_t mbound = __riscv_vmsge_vx_i32m1_b32(vq, d, vl);
                vbool32_t mactive = __riscv_vmand_mm_b32(mprime, mbound, vl);
                if (__riscv_vcpop_m_b32(mactive, vl) == 0) {
                    break;
                }

                vint32m1_t vrem = __riscv_vrem_vx_i32m1(vn, d, vl);
                vbool32_t mdiv0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                vbool32_t mdiv = __riscv_vmand_mm_b32(mdiv0, mactive, vl);
                mprime = __riscv_vmand_mm_b32(mprime, __riscv_vmnot_m_b32(mdiv, vl), vl);
            }

            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, mprime, vl);
            __riscv_vse32_v_i32m1(row_out + c, vflags, vl);

            c += (int)vl;
        }
    } else {
        for (int c = 0; c < cols; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
            vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(next + c, vzero, vl);
            c += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *out_row = output + r * cols;

        if (cols == 1) {
            out_row[0] = prev[0] + cur[0] + next[0];
        } else {
            int sum0 = prev[0] + cur[0] + next[0];
            sum0 += prev[1] + cur[1] + next[1];
            out_row[0] = sum0;

            if (cols > 2) {
                int c = 1;
                int interior_end = cols - 1;
                while (c < interior_end) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(interior_end - c));

                    vint32m1_t vpl = __riscv_vle32_v_i32m1(prev + c - 1, vl);
                    vint32m1_t vpc = __riscv_vle32_v_i32m1(prev + c, vl);
                    vint32m1_t vpr = __riscv_vle32_v_i32m1(prev + c + 1, vl);
                    vint32m1_t vsum = __riscv_vadd_vv_i32m1(vpl, vpc, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vpr, vl);

                    vint32m1_t vcl = __riscv_vle32_v_i32m1(cur + c - 1, vl);
                    vint32m1_t vcc = __riscv_vle32_v_i32m1(cur + c, vl);
                    vint32m1_t vcr = __riscv_vle32_v_i32m1(cur + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vcl, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vcc, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vcr, vl);

                    vint32m1_t vnl = __riscv_vle32_v_i32m1(next + c - 1, vl);
                    vint32m1_t vnc = __riscv_vle32_v_i32m1(next + c, vl);
                    vint32m1_t vnr = __riscv_vle32_v_i32m1(next + c + 1, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vnl, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vnc, vl);
                    vsum = __riscv_vadd_vv_i32m1(vsum, vnr, vl);

                    __riscv_vse32_v_i32m1(out_row + c, vsum, vl);
                    c += (int)vl;
                }
            }

            int last = cols - 1;
            int sumN = prev[last] + cur[last] + next[last];
            sumN += prev[last - 1] + cur[last - 1] + next[last - 1];
            out_row[last] = sumN;
        }

        if (r + 1 >= rows) {
            break;
        }

        int *tmp = prev;
        prev = cur;
        cur = next;
        next = tmp;

        int load_row = r + 2;
        if (load_row < rows) {
            const int *row_in = matrix + load_row * cols;
            int *row_out = next;
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vn = __riscv_vle32_v_i32m1(row_in + c, vl);

                vbool32_t mprime = __riscv_vmsge_vx_i32m1_b32(vn, 2, vl);
                for (int d = 2;; ++d) {
                    vint32m1_t vq = __riscv_vdiv_vx_i32m1(vn, d, vl);
                    vbool32_t mbound = __riscv_vmsge_vx_i32m1_b32(vq, d, vl);
                    vbool32_t mactive = __riscv_vmand_mm_b32(mprime, mbound, vl);
                    if (__riscv_vcpop_m_b32(mactive, vl) == 0) {
                        break;
                    }

                    vint32m1_t vrem = __riscv_vrem_vx_i32m1(vn, d, vl);
                    vbool32_t mdiv0 = __riscv_vmseq_vx_i32m1_b32(vrem, 0, vl);
                    vbool32_t mdiv = __riscv_vmand_mm_b32(mdiv0, mactive, vl);
                    mprime = __riscv_vmand_mm_b32(mprime, __riscv_vmnot_m_b32(mdiv, vl), vl);
                }

                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vflags = __riscv_vmerge_vxm_i32m1(vzero, 1, mprime, vl);
                __riscv_vse32_v_i32m1(row_out + c, vflags, vl);

                c += (int)vl;
            }
        } else {
            for (int c = 0; c < cols; ) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vl);
                __riscv_vse32_v_i32m1(next + c, vzero, vl);
                c += (int)vl;
            }
        }
    }
}
