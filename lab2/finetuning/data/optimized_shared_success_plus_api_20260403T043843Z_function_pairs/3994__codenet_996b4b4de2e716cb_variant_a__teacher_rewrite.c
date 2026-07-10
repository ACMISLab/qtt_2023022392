/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 3994
 * Dataset record id: teacher::codenet_996b4b4de2e716cb_variant_a::grounded_direct_v1
 * sample_id: codenet_996b4b4de2e716cb_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_fission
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
int prune_zero_with_predecessor(int *arr, int n, int *removed, int *removed_count, int *removed_sum) {
    int read = 0;
    int write = 0;
    int out_count = 0;
    int sum = 0;

    while (read < n) {
        int cur = arr[read];
        if (cur == 0 && write > 0) {
            int prev = arr[write - 1];
            if (removed != 0) {
                removed[out_count] = prev;
            }
            out_count++;
            sum += prev;
            write--;
            read++;
        } else {
            arr[write] = cur;
            write++;
            read++;
        }
    }

    if (removed_count != 0) {
        *removed_count = out_count;
    }
    if (removed_sum != 0) {
        *removed_sum = sum;
    }

    return write;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int prune_zero_with_predecessor(int *arr, int n, int *removed, int *removed_count, int *removed_sum)
{
    int read = 0;
    int write = 0;
    int out_count = 0;

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)-1);
    vint32m1_t sum_acc = __riscv_vmv_v_x_i32m1(0, vlmax);

    while (read < n) {
        int run_start = read;
        while (read < n && arr[read] != 0) {
            ++read;
        }

        int run_len = read - run_start;
        if (run_len > 0) {
            int copied = 0;
            while (copied < run_len) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(run_len - copied));
                vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(arr + run_start + copied), vl);
                __riscv_vse32_v_i32m1((int32_t *)(arr + write + copied), v, vl);
                copied += (int)vl;
            }
            write += run_len;
        }

        int zero_start = read;
        while (read < n && arr[read] == 0) {
            ++read;
        }

        int zero_len = read - zero_start;
        if (zero_len > 0) {
            int pops = zero_len < write ? zero_len : write;
            int remain_zeros = zero_len - pops;

            int popped = 0;
            while (popped < pops) {
                size_t vl = __riscv_vsetvl_e32m1((size_t)(pops - popped));
                const int32_t *src = (const int32_t *)(arr + (write - 1 - popped));
                vint32m1_t v = __riscv_vlse32_v_i32m1(src, -(ptrdiff_t)sizeof(int32_t), vl);

                if (removed != 0) {
                    __riscv_vse32_v_i32m1((int32_t *)(removed + out_count + popped), v, vl);
                }

                sum_acc = __riscv_vadd_vv_i32m1(sum_acc, v, vl);
                popped += (int)vl;
            }

            out_count += pops;
            write -= pops;

            if (remain_zeros > 0) {
                int pushed = 0;
                while (pushed < remain_zeros) {
                    size_t vl = __riscv_vsetvl_e32m1((size_t)(remain_zeros - pushed));
                    __riscv_vse32_v_i32m1((int32_t *)(arr + write + pushed), __riscv_vmv_v_x_i32m1(0, vl), vl);
                    pushed += (int)vl;
                }
                write += remain_zeros;
            }
        }
    }

    vint32m1_t sum_red =
        __riscv_vredsum_vs_i32m1_i32m1(sum_acc, __riscv_vmv_v_x_i32m1(0, 1), vlmax);
    int32_t sum32;
    __riscv_vse32_v_i32m1(&sum32, sum_red, 1);

    if (removed_count != 0) {
        *removed_count = out_count;
    }
    if (removed_sum != 0) {
        *removed_sum = (int)sum32;
    }

    return write;
}
