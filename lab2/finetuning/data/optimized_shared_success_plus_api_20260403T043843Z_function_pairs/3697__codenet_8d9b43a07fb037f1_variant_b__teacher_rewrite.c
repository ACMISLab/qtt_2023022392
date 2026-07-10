/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3697
 * Dataset record id: teacher::codenet_8d9b43a07fb037f1_variant_b::grounded_direct_v1
 * sample_id: codenet_8d9b43a07fb037f1_variant_b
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
void accumulate_prime_blocks(const int *matrix, int rows, int cols, int maxn, int block_h, int block_w, unsigned char *prime, int *prefix, int *out) {
    if (!matrix || !prime || !prefix || !out || rows <= 0 || cols <= 0 || maxn < 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int i = 0; i <= maxn; ++i) {
        prime[i] = (unsigned char)(i & 1);
    }
    prime[0] = 0;
    if (maxn >= 1) prime[1] = 0;
    if (maxn >= 2) prime[2] = 1;
    for (int i = 4; i <= maxn; i += 2) {
        prime[i] = 0;
    }
    for (int p = 3; (long long)p * (long long)p <= maxn; p += 2) {
        if (!prime[p]) continue;
        for (int m = p * p; m <= maxn; m += (p << 1)) {
            prime[m] = 0;
        }
    }

    int stride = cols + 1;
    for (int c = 0; c < stride; ++c) {
        prefix[c] = 0;
    }
    for (int r = 1; r <= rows; ++r) {
        prefix[r * stride] = 0;
    }

    for (int r = 0; r < rows; ++r) {
        int row_acc = 0;
        int src_base = r * cols;
        int up_base = r * stride;
        int cur_base = (r + 1) * stride;
        for (int c = 0; c < cols; ++c) {
            int v = matrix[src_base + c];
            int flag = (v >= 2 && v <= maxn) ? prime[v] : 0;
            row_acc += flag;
            prefix[cur_base + c + 1] = prefix[up_base + c + 1] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r2 = r + block_h;
        if (r2 > rows) r2 = rows;
        for (int c = 0; c < cols; ++c) {
            int c2 = c + block_w;
            if (c2 > cols) c2 = cols;
            out[r * cols + c] =
                prefix[r2 * stride + c2]
                - prefix[r * stride + c2]
                - prefix[r2 * stride + c]
                + prefix[r * stride + c];
        }
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void accumulate_prime_blocks(const int *matrix, int rows, int cols, int maxn, int block_h, int block_w, unsigned char *prime, int *prefix, int *out)
{
    if (!matrix || !prime || !prefix || !out || rows <= 0 || cols <= 0 || maxn < 0 || block_h <= 0 || block_w <= 0) {
        return;
    }

    for (int i = 0; i <= maxn; ++i) {
        prime[i] = (unsigned char)(i & 1);
    }
    prime[0] = 0;
    if (maxn >= 1) prime[1] = 0;
    if (maxn >= 2) prime[2] = 1;
    for (int i = 4; i <= maxn; i += 2) {
        prime[i] = 0;
    }
    for (int p = 3; (long long)p * (long long)p <= maxn; p += 2) {
        if (!prime[p]) continue;
        for (int m = p * p; m <= maxn; m += (p << 1)) {
            prime[m] = 0;
        }
    }

    int stride = cols + 1;

    {
        int total = (rows + 1) * stride;
        int i = 0;
        for (; i < total; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(total - i));
            vint32m1_t vz = __riscv_vmv_v_x_i32m1(0, vl);
            __riscv_vse32_v_i32m1(prefix + i, vz, vl);
            i += (int)vl;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int row_acc = 0;
        int src_base = r * cols;
        int up_base = r * stride;
        int cur_base = (r + 1) * stride;
        for (int c = 0; c < cols; ++c) {
            int v = matrix[src_base + c];
            int flag = (v >= 2 && v <= maxn) ? (int)prime[v] : 0;
            row_acc += flag;
            prefix[cur_base + c + 1] = prefix[up_base + c + 1] + row_acc;
        }
    }

    for (int r = 0; r < rows; ++r) {
        int r2 = r + block_h;
        if (r2 > rows) r2 = rows;

        int base_r2 = r2 * stride;
        int base_r = r * stride;
        int out_base = r * cols;

        int main_count = cols - block_w + 1;
        if (main_count < 0) main_count = 0;

        int c = 0;
        for (; c < main_count; ) {
            size_t vl = __riscv_vsetvl_e32m1((size_t)(main_count - c));
            vint32m1_t va = __riscv_vle32_v_i32m1(prefix + base_r2 + c + block_w, vl);
            vint32m1_t vb = __riscv_vle32_v_i32m1(prefix + base_r + c + block_w, vl);
            vint32m1_t vc = __riscv_vle32_v_i32m1(prefix + base_r2 + c, vl);
            vint32m1_t vd = __riscv_vle32_v_i32m1(prefix + base_r + c, vl);

            vint32m1_t vad = __riscv_vadd_vv_i32m1(va, vd, vl);
            vint32m1_t vbc = __riscv_vadd_vv_i32m1(vb, vc, vl);
            vint32m1_t vout = __riscv_vsub_vv_i32m1(vad, vbc, vl);
            __riscv_vse32_v_i32m1(out + out_base + c, vout, vl);

            c += (int)vl;
        }

        for (; c < cols; ++c) {
            int c2 = c + block_w;
            if (c2 > cols) c2 = cols;
            out[out_base + c] =
                prefix[base_r2 + c2]
                - prefix[base_r + c2]
                - prefix[base_r2 + c]
                + prefix[base_r + c];
        }
    }
}
