/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4864
 * Dataset record id: teacher::codenet_be77de266fba458e_simple_seed::grounded_direct_v1
 * sample_id: codenet_be77de266fba458e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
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
int shortest_path_linear(const char *a, int n, int from, int to, int *d) {
  int i = 0;
  while (i < n) {
    d[i] = -1;
    ++i;
  }
  if (from < 0 || from >= n || to < 0 || to >= n || a[from] == 'X' || a[to] == 'X') {
    return -1;
  }
  d[from] = 0;
  i = from;
  int step = (to > from) ? 1 : -1;
  while (i != to) {
    int next = i + step;
    if (a[next] == 'X') {
      return -1;
    }
    d[next] = d[i] + 1;
    i = next;
  }
  return d[to];
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int shortest_path_linear(const char *a, int n, int from, int to, int *d)
{
  int i = 0;
  while (i < n) {
    unsigned long vl = (unsigned long)__riscv_vsetvl_e32m1((unsigned long)(n - i));
    vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
    __riscv_vse32_v_i32m1(d + i, vneg1, vl);
    i += (int)vl;
  }

  if (from < 0 || from >= n || to < 0 || to >= n || a[from] == 'X' || a[to] == 'X') {
    return -1;
  }

  d[from] = 0;
  if (from == to) {
    return 0;
  }

  int step = (to > from) ? 1 : -1;
  int remaining = (to > from) ? (to - from) : (from - to);
  int cur = from;
  int dist_done = 0;

  long stride_c = (long)step;
  long stride_d = (long)step * (long)sizeof(*d);

  while (dist_done < remaining) {
    int todo = remaining - dist_done;
    size_t vl = __riscv_vsetvl_e32m1((size_t)todo);

    const unsigned char *p = (const unsigned char *)(a + cur + step);
    vuint8m1_t vc = __riscv_vlse8_v_u8m1(p, stride_c, vl);
    vbool8_t mx = __riscv_vmseq_vx_u8m1_b8(vc, (unsigned char)'X', vl);
    long first_x = __riscv_vfirst_m_b8(mx, vl);

    if (first_x >= 0) {
      size_t before = (size_t)first_x;
      if (before) {
        vuint32m1_t vid = __riscv_vid_v_u32m1(before);
        vuint32m1_t vdist = __riscv_vadd_vx_u32m1(vid, (uint32_t)(dist_done + 1), before);
        __riscv_vsse32_v_u32m1((uint32_t *)(d + cur + step), stride_d, vdist, before);
      }
      return -1;
    }

    vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
    vuint32m1_t vdist = __riscv_vadd_vx_u32m1(vid, (uint32_t)(dist_done + 1), vl);
    __riscv_vsse32_v_u32m1((uint32_t *)(d + cur + step), stride_d, vdist, vl);

    dist_done += (int)vl;
    cur += step * (int)vl;
  }

  return remaining;
}
