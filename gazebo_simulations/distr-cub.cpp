/* cpp libraries */
#include <vector>
#include <cstddef>
#include <fstream>
#include <iostream>
#include <ostream>
#include <string>
#include <list>
#include <algorithm>
#include <stdio.h>
#include <math.h>
#include <filesystem>

/* Pinocchio libraries */
#include "pinocchio/eigen-common.hpp"
#include "pinocchio/algorithm/kinematics.hpp"
#include "pinocchio/algorithm/frames.hpp"
#include "pinocchio/algorithm/joint-configuration.hpp"

/* OpenMP */
#include "omp.h"

/* NMPC libraries */
#include "dibiman/nmpc/distr-nmpc.hpp"
#include "dibiman/nmpc/manipulator-nmpc.hpp"
#include "dibiman/utils/robot.hpp"
#include "dibiman/utils/utils.hpp"

#include <fatrop/fatrop.hpp>

using namespace pinocchio;

int 
main()
{
    /* __________________________________________ CONTROL START __________________________________________  */

    const std::vector<std::string> joint_list = {"r_shoulder_pitch", "r_shoulder_roll", "r_shoulder_yaw", "r_elbow", "r_wrist_prosup", "r_wrist_pitch", "r_wrist_yaw"};
    const std::vector<std::string> ids = {"right_icub_arm", "left_icub_arm"};
    const std::string ee_frame = "r_hand_dh_frame";
    const std::string model_path = "/home/ubuntu/dibiman/conf/model_FT.urdf";

    pinocchio::Model model = dibiman::returnReducedModel(model_path, joint_list);
    pinocchio::Data data = pinocchio::Data(model);

    const int horizon = 50;
    const int n_threads = 4;
    const double dt = 0.05;
    omp_set_num_threads(n_threads);
    dibiman::DecentralizedNMPC man(model, ee_frame, horizon, n_threads);
    // dibiman::ManipulatorNMPC man_cas(model, ee_frame, horizon);
    dibiman::OcpCosts q_costs; 
    // q_costs.x_k = 25;
    // q_costs.u_k = .5;
    // q_costs.x_K = 100;

    man.set_dt(dt);
    man.setCosts(q_costs);

    // man_cas.set_dt(dt);
    // man_cas.setCosts(q_costs);
    // man_cas.create();
  
    /* ______________ Initial velocity and position vectors ______________ */

    Eigen::VectorXd q(model.nv);
    q.setZero();

    Eigen::VectorXd v(model.nv);
    v.setZero();

    Eigen::VectorXd tau(model.nv);

    Eigen::VectorXd x(model.nv + model.nv);

    pinocchio::forwardKinematics(model, data, q);
    pinocchio::updateFramePlacements(model, data);

    /* ________________________________________________________ */

    const pinocchio::FrameIndex ee_idx = model.getFrameId(ee_frame);
    Eigen::VectorXd x_next(x.size());
    Eigen::VectorXd qref = pinocchio::randomConfiguration(model);

    man.setRef(qref);
    man.setTraj(q, qref, 15);

    for (int i = 0; i < 5; i++)
    {
        std::cout << man.traj->s_twist(i * dt) << "\n\n";
    }
    std::cout << getFrameVelocity(model, data, ee_idx, pinocchio::WORLD) << "\n\n";

    x << q, v;
    tau = man.solve(x);
    x_next = dibiman::descreteForwardDynamics(model, x, tau, dt);

    pinocchio::forwardKinematics(model, data, x_next.head(model.nq), x_next.tail(model.nv));
    std::cout << getFrameVelocity(model, data, ee_idx, pinocchio::WORLD) << "\n\n";

    // std::cout << "Return flag: " << int(ret) << std::endl;
    std::cout << man.ip_data->timing_statistics() << std::endl;
    std::cout << "tau for 0: " << pinocchio::rnea(model, data, q, v, v) << "\n\n";
    std::cout << "tau: " << tau.transpose() << "\n\n";
    std::cout << "x_nxt: " << x_next.transpose() << "\n\n";

    return 0;

    /* ____________ Simulation _________________ */

    const int T = 12;
    int N = (int)(T/dt);
    pinocchio::Motion s_twist;

    x << q, v;
    /* _________________ NMPC simulation over T time _________________ */
    for (int i = 0; i < 4; i++) {

        tau = man.solve(x);
        x_next = dibiman::descreteForwardDynamics(model, x, tau, dt);
        x = x_next;

        pinocchio::forwardKinematics(model, data, x.head(model.nq), x.tail(model.nv));
        pinocchio::updateFramePlacements(model, data);
        s_twist = getFrameVelocity(model, data, ee_idx, pinocchio::WORLD);

    }
    // std::cout << "Return flag: " << int(ret) << std::endl;
    std::cout << man.ip_data->timing_statistics() << std::endl;
    std::cout << "Final x: " << x.transpose() << "\n\n";
    std::cout << "Desired q: " << qref.transpose() << "\n\n";
    return 0;
}

