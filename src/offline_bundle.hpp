#pragma once

#include "tools.hpp"

#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

struct ImuMeasurement
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  double t{0.0};
  Eigen::Vector3d gyr{Eigen::Vector3d::Zero()};
  Eigen::Vector3d acc{Eigen::Vector3d::Zero()};
};

struct OfflineKeyframeRecord
{
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  int kf_id{0};
  int session_id{0};
  double state_time{0.0};
  double lidar_begin_time{0.0};
  double lidar_end_time{0.0};
  double image_time{-1.0};
  int img_match_status{0};
  std::string cloud_path;
  std::string image_path;
  std::string imu_path;
  IMUST state;
  std::vector<ImuMeasurement> imu_samples;
};

inline std::string DoubleToString(double value)
{
  std::ostringstream oss;
  oss << std::setprecision(17) << value;
  return oss.str();
}

inline void WriteOfflineKeyframeCsvHeader(std::ostream &os)
{
  os << "kf_id,session_id,state_time,lidar_begin_time,lidar_end_time,image_time,img_match_status,"
        "cloud_path,image_path,imu_path,px,py,pz,qx,qy,qz,qw,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz,gx,gy,gz"
     << std::endl;
}

inline void WriteOfflineKeyframeCsvRow(std::ostream &os, const OfflineKeyframeRecord &record)
{
  const Eigen::Quaterniond q(record.state.R);
  os << record.kf_id << ","
     << record.session_id << ","
     << DoubleToString(record.state_time) << ","
     << DoubleToString(record.lidar_begin_time) << ","
     << DoubleToString(record.lidar_end_time) << ","
     << DoubleToString(record.image_time) << ","
     << record.img_match_status << ","
     << record.cloud_path << ","
     << record.image_path << ","
     << record.imu_path << ","
     << DoubleToString(record.state.p.x()) << ","
     << DoubleToString(record.state.p.y()) << ","
     << DoubleToString(record.state.p.z()) << ","
     << DoubleToString(q.x()) << ","
     << DoubleToString(q.y()) << ","
     << DoubleToString(q.z()) << ","
     << DoubleToString(q.w()) << ","
     << DoubleToString(record.state.v.x()) << ","
     << DoubleToString(record.state.v.y()) << ","
     << DoubleToString(record.state.v.z()) << ","
     << DoubleToString(record.state.bg.x()) << ","
     << DoubleToString(record.state.bg.y()) << ","
     << DoubleToString(record.state.bg.z()) << ","
     << DoubleToString(record.state.ba.x()) << ","
     << DoubleToString(record.state.ba.y()) << ","
     << DoubleToString(record.state.ba.z()) << ","
     << DoubleToString(record.state.g.x()) << ","
     << DoubleToString(record.state.g.y()) << ","
     << DoubleToString(record.state.g.z())
     << std::endl;
}

inline void WriteImuCsv(std::ostream &os, const std::vector<ImuMeasurement> &measurements)
{
  os << "t,wx,wy,wz,ax,ay,az" << std::endl;
  for (const ImuMeasurement &measurement : measurements)
  {
    os << DoubleToString(measurement.t) << ","
       << DoubleToString(measurement.gyr.x()) << ","
       << DoubleToString(measurement.gyr.y()) << ","
       << DoubleToString(measurement.gyr.z()) << ","
       << DoubleToString(measurement.acc.x()) << ","
       << DoubleToString(measurement.acc.y()) << ","
       << DoubleToString(measurement.acc.z())
       << std::endl;
  }
}
