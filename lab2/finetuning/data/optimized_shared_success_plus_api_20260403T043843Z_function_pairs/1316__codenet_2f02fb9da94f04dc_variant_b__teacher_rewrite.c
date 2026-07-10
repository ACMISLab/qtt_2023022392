/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1316
 * Dataset record id: teacher::codenet_2f02fb9da94f04dc_variant_b::grounded_direct_v1
 * sample_id: codenet_2f02fb9da94f04dc_variant_b
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_fission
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
long long cascade_downhill_mass(int rows, int cols, const int height[rows][cols], int mass[rows][cols], int start_r, int start_c) {
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return 0;
    }

    int capacity = rows * cols;
    int curr_r[capacity];
    int curr_c[capacity];
    int next_r[capacity];
    int next_c[capacity];
    unsigned char in_next[rows][cols];

    long long total_moved = 0;
    int curr_count = 1;
    curr_r[0] = start_r;
    curr_c[0] = start_c;

    while (curr_count > 0) {
        int r = 0;
        while (r < rows) {
            int c = 0;
            while (c < cols) {
                in_next[r][c] = 0;
                c++;
            }
            r++;
        }

        int next_count = 0;
        int idx = 0;
        while (idx < curr_count) {
            int cr = curr_r[idx];
            int cc = curr_c[idx];
            idx++;

            if (mass[cr][cc] < 4) {
                continue;
            }

            int base = mass[cr][cc] / 4;
            int moved_here = 0;
            int k = 0;
            while (k < 4) {
                int nr = cr;
                int nc = cc;

                if (k == 0) {
                    nr = cr - 1;
                } else if (k == 1) {
                    nr = cr + 1;
                } else if (k == 2) {
                    nc = cc - 1;
                } else {
                    nc = cc + 1;
                }

                if (nr >= 0 && nr < rows && nc >= 0 && nc < cols &&
                    height[nr][nc] < height[cr][cc] && mass[cr][cc] > 0) {
                    int send = base;
                    if (send > mass[cr][cc]) {
                        send = mass[cr][cc];
                    }
                    if (send > 0) {
                        mass[cr][cc] -= send;
                        mass[nr][nc] += send;
                        total_moved += send;
                        moved_here = 1;

                        if (!in_next[nr][nc]) {
                            in_next[nr][nc] = 1;
                            next_r[next_count] = nr;
                            next_c[next_count] = nc;
                            next_count++;
                        }
                    }
                }
                k++;
            }

            if (moved_here && mass[cr][cc] >= 4 && !in_next[cr][cc]) {
                in_next[cr][cc] = 1;
                next_r[next_count] = cr;
                next_c[next_count] = cc;
                next_count++;
            }
        }

        int i = 0;
        while (i < next_count) {
            curr_r[i] = next_r[i];
            curr_c[i] = next_c[i];
            i++;
        }
        curr_count = next_count;
    }

    return total_moved;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
long long cascade_downhill_mass(int rows, int cols, const int height[rows][cols], int mass[rows][cols], int start_r, int start_c)
{
    if (rows <= 0 || cols <= 0) {
        return 0;
    }
    if (start_r < 0 || start_r >= rows || start_c < 0 || start_c >= cols) {
        return 0;
    }

    int capacity = rows * cols;
    int curr_r[capacity];
    int curr_c[capacity];
    int next_r[capacity];
    int next_c[capacity];

    int in_next_words = (capacity + 7) >> 3;
    int64_t in_next64[in_next_words];
    unsigned char *in_next = (unsigned char *)in_next64;

    long long total_moved = 0;
    int curr_count = 1;
    curr_r[0] = start_r;
    curr_c[0] = start_c;

    int32_t *mass_flat = (int32_t *)&mass[0][0];

    while (curr_count > 0) {
        size_t wi = 0;
        while (wi < (size_t)in_next_words) {
            size_t vl = __riscv_vsetvl_e64m1((size_t)in_next_words - wi);
            vint64m1_t vz = __riscv_vmv_v_x_i64m1((int64_t)0, vl);
            __riscv_vse64_v_i64m1((int64_t *)in_next64 + wi, vz, vl);
            wi += vl;
        }

        size_t vl4 = __riscv_vsetvl_e32m1(4);
        int next_count = 0;
        int idx = 0;
        while (idx < curr_count) {
            int cr = curr_r[idx];
            int cc = curr_c[idx];
            idx++;

            int m0 = mass[cr][cc];
            if (m0 < 4) {
                continue;
            }

            int base = m0 / 4;
            int h0 = height[cr][cc];

            uint32_t elig_u[4] = {0, 0, 0, 0};
            uint32_t off_u[4] = {0, 0, 0, 0};
            int count = 0;

            if (cr > 0) {
                int nr = cr - 1;
                int nc = cc;
                if (height[nr][nc] < h0) {
                    int npos = nr * cols + nc;
                    elig_u[0] = 1;
                    off_u[0] = (uint32_t)npos * (uint32_t)sizeof(int32_t);
                    count++;
                    if (!in_next[npos]) {
                        in_next[npos] = 1;
                        next_r[next_count] = nr;
                        next_c[next_count] = nc;
                        next_count++;
                    }
                }
            }

            if (cr + 1 < rows) {
                int nr = cr + 1;
                int nc = cc;
                if (height[nr][nc] < h0) {
                    int npos = nr * cols + nc;
                    elig_u[1] = 1;
                    off_u[1] = (uint32_t)npos * (uint32_t)sizeof(int32_t);
                    count++;
                    if (!in_next[npos]) {
                        in_next[npos] = 1;
                        next_r[next_count] = nr;
                        next_c[next_count] = nc;
                        next_count++;
                    }
                }
            }

            if (cc > 0) {
                int nr = cr;
                int nc = cc - 1;
                if (height[nr][nc] < h0) {
                    int npos = nr * cols + nc;
                    elig_u[2] = 1;
                    off_u[2] = (uint32_t)npos * (uint32_t)sizeof(int32_t);
                    count++;
                    if (!in_next[npos]) {
                        in_next[npos] = 1;
                        next_r[next_count] = nr;
                        next_c[next_count] = nc;
                        next_count++;
                    }
                }
            }

            if (cc + 1 < cols) {
                int nr = cr;
                int nc = cc + 1;
                if (height[nr][nc] < h0) {
                    int npos = nr * cols + nc;
                    elig_u[3] = 1;
                    off_u[3] = (uint32_t)npos * (uint32_t)sizeof(int32_t);
                    count++;
                    if (!in_next[npos]) {
                        in_next[npos] = 1;
                        next_r[next_count] = nr;
                        next_c[next_count] = nc;
                        next_count++;
                    }
                }
            }

            if (count) {
                vuint32m1_t voff = __riscv_vle32_v_u32m1(off_u, vl4);
                vuint32m1_t velig = __riscv_vle32_v_u32m1(elig_u, vl4);
                vbool32_t m_elig = __riscv_vmsne_vx_u32m1_b32(velig, 0u, vl4);

                vint32m1_t vm = __riscv_vluxei32_v_i32m1_m(
                    m_elig, (const int32_t *)mass_flat, voff, vl4);
                vint32m1_t vm_new = __riscv_vadd_vx_i32m1(vm, base, vl4);
                __riscv_vsuxei32_v_i32m1_m(m_elig, mass_flat, voff, vm_new, vl4);

                mass[cr][cc] = m0 - base * count;
                total_moved += (long long)base * (long long)count;
            }

            if (count && mass[cr][cc] >= 4) {
                int cpos = cr * cols + cc;
                if (!in_next[cpos]) {
                    in_next[cpos] = 1;
                    next_r[next_count] = cr;
                    next_c[next_count] = cc;
                    next_count++;
                }
            }
        }

        int i = 0;
        while (i < next_count) {
            curr_r[i] = next_r[i];
            curr_c[i] = next_c[i];
            i++;
        }
        curr_count = next_count;
    }

    return total_moved;
}
