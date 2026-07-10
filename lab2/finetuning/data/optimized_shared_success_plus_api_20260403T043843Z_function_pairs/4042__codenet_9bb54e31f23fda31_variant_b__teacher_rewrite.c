/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4042
 * Dataset record id: teacher::codenet_9bb54e31f23fda31_variant_b::grounded_direct_v1
 * sample_id: codenet_9bb54e31f23fda31_variant_b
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
int evolve_decimal_matrix(int rounds, int rows, int cols, int mat[rows][cols], int scratch[rows][cols])
{
    if (rounds <= 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = mat[r][c] % 10;
            if (v < 0) {
                v += 10;
            }
            mat[r][c] = v;
        }
    }

    for (int step = 0; step < rounds; ++step) {
        for (int r = 0; r < rows; ++r) {
            int carry = 0;
            int factor = 2 + ((step + r) % 17);
            int offset = (step + r) % cols;

            for (int c = 0; c < cols; ++c) {
                int idx = (c + offset) % cols;
                int temp = mat[r][idx] * factor + carry;
                carry = temp / 10;
                mat[r][idx] = temp % 10;
            }

            for (int c = 0; c < cols && carry > 0; ++c) {
                int idx = (offset + c) % cols;
                int temp = mat[r][idx] + carry;
                carry = temp / 10;
                mat[r][idx] = temp % 10;
            }
        }

        for (int br = 0; br < rows; br += 2) {
            int r_end = br + 2;
            if (r_end > rows) {
                r_end = rows;
            }

            for (int bc = 0; bc < cols; bc += 4) {
                int c_end = bc + 4;
                if (c_end > cols) {
                    c_end = cols;
                }

                for (int r = br; r < r_end; ++r) {
                    for (int c = bc; c < c_end; ++c) {
                        int sum = mat[r][c];
                        if (r > 0) {
                            sum += mat[r - 1][c];
                        }
                        if (r + 1 < rows) {
                            sum += mat[r + 1][c];
                        }
                        if (c > 0) {
                            sum += mat[r][c - 1];
                        }
                        if (c + 1 < cols) {
                            sum += mat[r][c + 1];
                        }
                        scratch[r][c] = sum % 10;
                    }
                }
            }
        }

        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < cols; ++c) {
                mat[r][c] = scratch[r][c];
            }
        }
    }

    int checksum = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            checksum = (checksum * 31 + mat[r][c] + r + c) % 1000003;
        }
    }

    return checksum;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int evolve_decimal_matrix(int rounds, int rows, int cols, int mat[rows][cols], int scratch[rows][cols])
{
    if (rounds <= 0 || rows <= 0 || cols <= 0) {
        return 0;
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int v = mat[r][c] % 10;
            if (v < 0) {
                v += 10;
            }
            mat[r][c] = v;
        }
    }

    for (int step = 0; step < rounds; ++step) {
        for (int r = 0; r < rows; ++r) {
            int carry = 0;
            int factor = 2 + ((step + r) % 17);
            int offset = (step + r) % cols;

            for (int c = 0; c < cols; ++c) {
                int idx = (c + offset) % cols;
                int temp = mat[r][idx] * factor + carry;
                carry = temp / 10;
                mat[r][idx] = temp % 10;
            }

            for (int c = 0; c < cols && carry > 0; ++c) {
                int idx = (offset + c) % cols;
                int temp = mat[r][idx] + carry;
                carry = temp / 10;
                mat[r][idx] = temp % 10;
            }
        }

        for (int r = 0; r < rows; ++r) {
            int up0 = (r > 0) ? mat[r - 1][0] : 0;
            int down0 = (r + 1 < rows) ? mat[r + 1][0] : 0;
            if (cols == 1) {
                scratch[r][0] = (mat[r][0] + up0 + down0) % 10;
                continue;
            }

            scratch[r][0] = (mat[r][0] + up0 + down0 + mat[r][1]) % 10;

            int c = 1;
            while (c < cols - 1) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - 1 - c));

                vint32m1_t vc = __riscv_vle32_v_i32m1(&mat[r][c], vl);
                vint32m1_t vlft = __riscv_vle32_v_i32m1(&mat[r][c - 1], vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1(&mat[r][c + 1], vl);
                vint32m1_t vup = (r > 0) ? __riscv_vle32_v_i32m1(&mat[r - 1][c], vl) : __riscv_vmv_v_x_i32m1(0, vl);
                vint32m1_t vdn = (r + 1 < rows) ? __riscv_vle32_v_i32m1(&mat[r + 1][c], vl) : __riscv_vmv_v_x_i32m1(0, vl);

                vint32m1_t vs = __riscv_vadd_vv_i32m1(vc, vlft, vl);
                vs = __riscv_vadd_vv_i32m1(vs, vrgt, vl);
                vs = __riscv_vadd_vv_i32m1(vs, vup, vl);
                vs = __riscv_vadd_vv_i32m1(vs, vdn, vl);

                vint32m1_t rem = vs;
                for (int rep = 0; rep < 4; ++rep) {
                    vbool32_t m = __riscv_vmsge_vx_i32m1_b32(rem, 10, vl);
                    vint32m1_t sub = __riscv_vsub_vx_i32m1(rem, 10, vl);
                    rem = __riscv_vmerge_vvm_i32m1(rem, sub, m, vl);
                }

                __riscv_vse32_v_i32m1(&scratch[r][c], rem, vl);

                c += (int)vl;
            }

            int last = cols - 1;
            int up1 = (r > 0) ? mat[r - 1][last] : 0;
            int down1 = (r + 1 < rows) ? mat[r + 1][last] : 0;
            scratch[r][last] = (mat[r][last] + up1 + down1 + mat[r][last - 1]) % 10;
        }

        for (int r = 0; r < rows; ++r) {
            int c = 0;
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));
                vint32m1_t v = __riscv_vle32_v_i32m1(&scratch[r][c], vl);
                __riscv_vse32_v_i32m1(&mat[r][c], v, vl);
                c += (int)vl;
            }
        }
    }

    int checksum = 0;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            checksum = (checksum * 31 + mat[r][c] + r + c) % 1000003;
        }
    }

    return checksum;
}
