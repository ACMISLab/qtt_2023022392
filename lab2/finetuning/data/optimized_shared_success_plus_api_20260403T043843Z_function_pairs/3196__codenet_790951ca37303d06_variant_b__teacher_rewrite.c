/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3196
 * Dataset record id: teacher::codenet_790951ca37303d06_variant_b::grounded_direct_v1
 * sample_id: codenet_790951ca37303d06_variant_b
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
void accumulate_prime_neighbors(const int *grid, int rows, int cols, int max_n, unsigned char *prime, int *out) {
    if (!grid || !prime || !out || rows <= 0 || cols <= 0 || max_n < 0) {
        return;
    }

    for (int i = 0; i <= max_n; ++i) {
        prime[i] = 1;
    }
    prime[0] = 0;
    if (max_n >= 1) {
        prime[1] = 0;
    }

    for (int i = 2; i * i <= max_n; ++i) {
        if (prime[i]) {
            for (int j = i * i; j <= max_n; j += i) {
                prime[j] = 0;
            }
        }
    }

    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            int sum = 0;
            int r0 = (r > 0) ? (r - 1) : r;
            int r1 = (r + 1 < rows) ? (r + 1) : r;
            int c0 = (c > 0) ? (c - 1) : c;
            int c1 = (c + 1 < cols) ? (c + 1) : c;

            for (int rr = r0; rr <= r1; ++rr) {
                int base = rr * cols;
                for (int cc = c0; cc <= c1; ++cc) {
                    int v = grid[base + cc];
                    if (v >= 2 && v <= max_n && prime[v]) {
                        sum += v;
                    }
                }
            }

            out[r * cols + c] = sum;
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_neighbors(const int *grid, int rows, int cols, int max_n, unsigned char *prime, int *out)
{
    if (!grid || !prime || !out || rows <= 0 || cols <= 0 || max_n < 0) {
        return;
    }

    for (int i = 0; i <= max_n; ) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(max_n + 1 - i));
        vuint8m1_t vone = __riscv_vmv_v_x_u8m1(1, vl);
        __riscv_vse8_v_u8m1((uint8_t *)(prime + i), vone, vl);
        i += (int)vl;
    }
    prime[0] = 0;
    if (max_n >= 1) {
        prime[1] = 0;
    }

    for (int i = 2; i * i <= max_n; ++i) {
        if (prime[i]) {
            for (int j = i * i; j <= max_n; j += i) {
                prime[j] = 0;
            }
        }
    }

    int hbuf0[cols];
    int hbuf1[cols];
    int hbuf2[cols];
    int fbuf[cols];

    int *h_prev = 0;
    int *h_curr = hbuf0;
    int *h_next = 0;
    int *h_free = hbuf2;

    {
        const int *g = grid;
        for (int c = 0; c < cols; ++c) {
            int v = g[c];
            fbuf[c] = (v >= 2 && v <= max_n && prime[v]) ? v : 0;
        }
        if (cols == 1) {
            h_curr[0] = fbuf[0];
        } else {
            h_curr[0] = fbuf[0] + fbuf[1];
            int c = 1;
            int rem = cols - 2;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + c - 1), vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + c), vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + c + 1), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vl);
                __riscv_vse32_v_i32m1((int32_t *)(h_curr + c), vsum, vl);
                c += (int)vl;
                rem -= (int)vl;
            }
            h_curr[cols - 1] = fbuf[cols - 2] + fbuf[cols - 1];
        }
    }

    if (rows > 1) {
        h_next = hbuf1;
        const int *g = grid + cols;
        for (int c = 0; c < cols; ++c) {
            int v = g[c];
            fbuf[c] = (v >= 2 && v <= max_n && prime[v]) ? v : 0;
        }
        if (cols == 1) {
            h_next[0] = fbuf[0];
        } else {
            h_next[0] = fbuf[0] + fbuf[1];
            int c = 1;
            int rem = cols - 2;
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + c - 1), vl);
                vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + c), vl);
                vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + c + 1), vl);
                vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlft, vmid, vl);
                vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vl);
                __riscv_vse32_v_i32m1((int32_t *)(h_next + c), vsum, vl);
                c += (int)vl;
                rem -= (int)vl;
            }
            h_next[cols - 1] = fbuf[cols - 2] + fbuf[cols - 1];
        }
    }

    for (int r = 0; r < rows; ++r) {
        int *dst = out + r * cols;
        int c = 0;
        int rem = cols;

        if (rows == 1) {
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(h_curr + c), vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + c), v0, vl);
                c += (int)vl;
                rem -= (int)vl;
            }
        } else if (r == 0) {
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(h_curr + c), vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(h_next + c), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + c), vs, vl);
                c += (int)vl;
                rem -= (int)vl;
            }
        } else if (r == rows - 1) {
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(h_prev + c), vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(h_curr + c), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + c), vs, vl);
                c += (int)vl;
                rem -= (int)vl;
            }
        } else {
            while (rem > 0) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)rem);
                vint32m1_t v0 = __riscv_vle32_v_i32m1((const int32_t *)(h_prev + c), vl);
                vint32m1_t v1 = __riscv_vle32_v_i32m1((const int32_t *)(h_curr + c), vl);
                vint32m1_t v2 = __riscv_vle32_v_i32m1((const int32_t *)(h_next + c), vl);
                vint32m1_t vs = __riscv_vadd_vv_i32m1(v0, v1, vl);
                vs = __riscv_vadd_vv_i32m1(vs, v2, vl);
                __riscv_vse32_v_i32m1((int32_t *)(dst + c), vs, vl);
                c += (int)vl;
                rem -= (int)vl;
            }
        }

        if (r + 1 < rows) {
            int *old_prev = h_prev;
            h_prev = h_curr;
            h_curr = h_next;

            if (r + 2 < rows) {
                int *target = old_prev ? old_prev : h_free;
                const int *g = grid + (r + 2) * cols;
                for (int cc = 0; cc < cols; ++cc) {
                    int v = g[cc];
                    fbuf[cc] = (v >= 2 && v <= max_n && prime[v]) ? v : 0;
                }
                if (cols == 1) {
                    target[0] = fbuf[0];
                } else {
                    target[0] = fbuf[0] + fbuf[1];
                    int cc = 1;
                    int rrem = cols - 2;
                    while (rrem > 0) {
                        size_t vl = __riscv_vsetvl_e32m1((size_t)rrem);
                        vint32m1_t vlft = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + cc - 1), vl);
                        vint32m1_t vmid = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + cc), vl);
                        vint32m1_t vrgt = __riscv_vle32_v_i32m1((const int32_t *)(fbuf + cc + 1), vl);
                        vint32m1_t vsum = __riscv_vadd_vv_i32m1(vlft, vmid, vl);
                        vsum = __riscv_vadd_vv_i32m1(vsum, vrgt, vl);
                        __riscv_vse32_v_i32m1((int32_t *)(target + cc), vsum, vl);
                        cc += (int)vl;
                        rrem -= (int)vl;
                    }
                    target[cols - 1] = fbuf[cols - 2] + fbuf[cols - 1];
                }
                h_next = target;
            } else {
                h_next = 0;
            }
        }
    }
}
