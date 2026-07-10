/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 0331
 * Dataset record id: teacher::codenet_02b5c397642ce2ee_variant_b::grounded_direct_v1
 * sample_id: codenet_02b5c397642ce2ee_variant_b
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
int propagate_digit_neighborhood(const int *src, int rows, int cols, int rounds, int *state, int *buffer) {
    if (src == 0 || state == 0 || buffer == 0 || rows <= 0 || cols <= 0 || rounds < 0) {
        return 0;
    }

    int cell_count = rows * cols;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int idx = r * cols + c;
            state[idx] = (src[idx] == 0) ? 1 : 0;
        }
    }

    for (int step = 0; step < rounds; ++step) {
        for (int br = 0; br < rows; br += 4) {
            int r_end = br + 4;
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
                        int sum = 0;
                        for (int d = 0; d <= 9; ++d) {
                            int cc = c - d;
                            if (cc >= 0) {
                                sum += state[r * cols + cc];
                            }

                            int rr = r - d;
                            if (d != 0 && rr >= 0) {
                                sum += state[rr * cols + c];
                            }
                        }

                        int idx = r * cols + c;
                        buffer[idx] = sum + ((src[idx] > step) ? 1 : 0);
                    }
                }
            }
        }

        for (int i = 0; i < cell_count; ++i) {
            state[i] = buffer[i];
        }
    }

    int total = 0;
    for (int i = 0; i < cell_count; ++i) {
        total += state[i];
    }
    return total;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int propagate_digit_neighborhood(const int *src, int rows, int cols, int rounds, int *state, int *buffer)
{
    if (src == 0 || state == 0 || buffer == 0 || rows <= 0 || cols <= 0 || rounds < 0) {
        return 0;
    }

    int cell_count = rows * cols;

    int i = 0;
    while (i < cell_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cell_count - i));
        vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + i), vl);
        vbool32_t mz = __riscv_vmseq_vx_i32m1_b32(vsrc, 0, vl);
        vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t vone = __riscv_vmerge_vxm_i32m1(vz, 1, mz, vl);
        __riscv_vse32_v_i32m1((int32_t *)(state + i), vone, vl);
        i += (int)vl;
    }

    for (int step = 0; step < rounds; ++step) {
        for (int r = 0; r < rows; ++r) {
            int row_off = r * cols;
            int max_up = (r < 9) ? r : 9;

            int c = 0;
            int prefix = (cols < 10) ? cols : 10;
            for (; c < prefix; ++c) {
                int sum = 0;
                for (int d = 0; d <= 9; ++d) {
                    int cc = c - d;
                    if (cc >= 0) {
                        sum += state[row_off + cc];
                    }

                    int rr = r - d;
                    if (d != 0 && rr >= 0) {
                        sum += state[rr * cols + c];
                    }
                }

                int idx = row_off + c;
                buffer[idx] = sum + ((src[idx] > step) ? 1 : 0);
            }

            const int32_t *row_ptr = (const int32_t *)(state + row_off);
            while (c < cols) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(cols - c));

                vint32m1_t sumv = __riscv_vle32_v_i32m1(row_ptr + c, vl);
                for (int d = 1; d <= 9; ++d) {
                    vint32m1_t hv = __riscv_vle32_v_i32m1(row_ptr + (c - d), vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, hv, vl);
                }

                for (int d = 1; d <= max_up; ++d) {
                    const int32_t *up_ptr = (const int32_t *)(state + (r - d) * cols + c);
                    vint32m1_t vv = __riscv_vle32_v_i32m1(up_ptr, vl);
                    sumv = __riscv_vadd_vv_i32m1(sumv, vv, vl);
                }

                vint32m1_t vsrc = __riscv_vle32_v_i32m1((const int32_t *)(src + row_off + c), vl);
                vbool32_t mgt = __riscv_vmsgt_vx_i32m1_b32(vsrc, step, vl);
                vint32m1_t vone = __riscv_vmerge_vxm_i32m1(__riscv_vmv_v_x_i32m1(0, vl), 1, mgt, vl);
                sumv = __riscv_vadd_vv_i32m1(sumv, vone, vl);

                __riscv_vse32_v_i32m1((int32_t *)(buffer + row_off + c), sumv, vl);

                c += (int)vl;
            }
        }

        i = 0;
        while (i < cell_count) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(cell_count - i));
            vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(buffer + i), vl);
            __riscv_vse32_v_i32m1((int32_t *)(state + i), v, vl);
            i += (int)vl;
        }
    }

    size_t vl1 = __riscv_vsetvl_e32m1(1);
    vint32m1_t accv = __riscv_vmv_v_x_i32m1(0, vl1);

    i = 0;
    while (i < cell_count) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(cell_count - i));
        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(state + i), vl);
        accv = __riscv_vredsum_vs_i32m1_i32m1(v, accv, vl);
        i += (int)vl;
    }

    int32_t total_buf[1];
    __riscv_vse32_v_i32m1(total_buf, accv, vl1);
    return (int)total_buf[0];
}
