// ---------------------------------------------------------------------------------------
// Basilisk code for simulating two-phase Liquid Filament Retraction Dynamics
// Quarter geometry, axisymmetric, water–air system
// ---------------------------------------------------------------------------------------

#include "axi.h"
#include "navier-stokes/centered.h"
#include "two-phase.h"
#include "tension.h"
#include "view.h"
#include "output.h"

// ------------------------------------------------------------------
// Grid and problem parameters
// ------------------------------------------------------------------
#define LEVEL 11
#define R0 1.0
#define A 15.0
#define Oh 0.0057

#define L   (A * R0)
#define L0  (L + 3 * R0)

// Water–air properties
#define RHO_RATIO 0.001   // rho_air / rho_water
#define MU_RATIO  0.01    // mu_air / mu_water
#define RHO 1.0

// Time control
#define tend 10.0
#define tout_interface 0.1
#define tout_tippos 0.2
#define tout_field 0.0
#define tout_neck 0.2

// AMR tolerances
#define uemax 0.0005
#define femax 0.0005

// ------------------------------------------------------------------
// Geometry: cylinder + hemispherical end (quarter domain)
// ------------------------------------------------------------------
double geometry (double x, double y)
{
  double Line_top   = y - R0;
  double Line_right = x - (L - R0);

  double rectangle = min(-Line_top, -Line_right);
  double Circle = sq(x - (L - R0)) + sq(y) - sq(R0);

  return max(rectangle, -Circle);
}

// ------------------------------------------------------------------
// Main program
// ------------------------------------------------------------------
int main()
{
  size(L0);
  init_grid(1 << LEVEL);

  rho1 = RHO;
  rho2 = RHO * RHO_RATIO;

  mu1 = Oh;
  mu2 = Oh * MU_RATIO;

  f.sigma = 1.0;

  //--------------------------------------------------------
  // left : Symmetry plane
  //--------------------------------------------------------
  u.n[left] = dirichlet(0.);
  u.t[left] = neumann(0.);

  p[left]  = neumann(0.);
  pf[left] = neumann(0.);
  f[left]  = neumann(0.);

  //--------------------------------------------------------
  // right : Open
  //--------------------------------------------------------
  u.n[right] = neumann(0.);
  u.t[right] = neumann(0.);

  p[right]  = dirichlet(0.);
  pf[right] = dirichlet(0.);
  f[right]  = neumann(0.);

  //--------------------------------------------------------
  // top : Open
  //--------------------------------------------------------
  u.n[top] = neumann(0.);
  u.t[top] = neumann(0.);

  p[top]  = dirichlet(0.);
  pf[top] = dirichlet(0.);
  f[top]  = neumann(0.);

  TOLERANCE = 1e-5;

  run();
}

// ------------------------------------------------------------------
// Initialization
// ------------------------------------------------------------------
event init (t = 0)
{
  fraction(f, geometry(x, y));
}

// ------------------------------------------------------------------
// Adaptive mesh refinement
// ------------------------------------------------------------------
event adapt (i++)
{
  scalar ff[];
  foreach()
    ff[] = f[];
  boundary({ff});

  adapt_wavelet({ff, f, u}, (double[]){femax, femax, uemax, uemax}, LEVEL);
}

// ------------------------------------------------------------------
// Interface output
// ------------------------------------------------------------------
event images (t += tout_interface)
{
  if (pid() == 0) {
    view(tx = -0.5, ty = -0.5);
    draw_vof("f");
    save("vof.mp4");

    char name[80];
    sprintf(name, "interface_%.2f.dat", t);
    FILE *fp = fopen(name, "w");
    output_facets(f, fp);
    fclose(fp);
  }
}

// ------------------------------------------------------------------
// Tip positions
// ------------------------------------------------------------------
event tip_position (t += tout_tippos)
{
  scalar pos[];
  position(f, pos, (coord){1, 0});
  boundary({pos});

  if (pid() == 0) {
    static FILE *fp = fopen("tip_positions.dat", "w");
    fprintf(fp, "%g %g\n",
            t, statsf(pos).max);
    fflush(fp);
  }
}

// ------------------------------------------------------------------
// Neck tracking
// ------------------------------------------------------------------
event track_neck (t += tout_neck)
{
  static bool broken = false;
  if (broken)
    return;

  scalar xpos[], ypos[];
  position(f, xpos, (coord){1, 0});
  position(f, ypos, (coord){0, 1});
  boundary({xpos, ypos});

  double xmax = statsf(xpos).max;

  double rmin = HUGE;

  foreach (reduction(min:rmin)) {
    if (xpos[] != nodata && ypos[] != nodata) {
      if (xpos[] < xmax - R0 && ypos[] > 0)
        rmin = min(rmin, ypos[]);
    }
  }

  double xNeck = 0.0;
  bool found = false;

  foreach (serial) {
    if (!found && xpos[] != nodata && ypos[] != nodata) {
      if (fabs(ypos[] - rmin) < 1e-12 &&
          xpos[] < xmax - R0 && ypos[] > 0) {
        xNeck = xpos[];
        found = true;
      }
    }
  }

  if (!broken && rmin < (1.0 / (1 << LEVEL))) {
    broken = true;
    if (pid() == 0)
      printf("Neck has broken at t = %g, x = %g, rmin = %g\n",
             t, xNeck, rmin);
  }

  if (pid() == 0) {
    static FILE *fp = NULL;
    if (!fp)
      fp = fopen("neck_radius.dat", "w");
    fprintf(fp, "%g %g %g\n", t, xNeck, rmin);
    fflush(fp);
  }
}

// ------------------------------------------------------------------
// End
// ------------------------------------------------------------------
event end (t = tend)
{
  dump("restart");
  if (pid() == 0)
    printf("Simulation complete at t = %g\n", t);
}
