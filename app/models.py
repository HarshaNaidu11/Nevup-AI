from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Text,
    DateTime,
    ForeignKey,
    create_engine,
)
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship, sessionmaker

Base = declarative_base()


class Trader(Base):
    __tablename__ = "traders"
    id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    sessions = relationship("Session", back_populates="trader")


class Session(Base):
    __tablename__ = "sessions"
    id = Column(String, primary_key=True)
    trader_id = Column(String, ForeignKey("traders.id"))
    session_date = Column(DateTime)
    summary = Column(Text)
    behavioral_label = Column(String)
    trader = relationship("Trader", back_populates="sessions")
    trades = relationship("Trade", back_populates="session")


class Trade(Base):
    __tablename__ = "trades"
    id = Column(String, primary_key=True)
    session_id = Column(String, ForeignKey("sessions.id"))
    timestamp = Column(DateTime)
    side = Column(String)
    size = Column(Float)
    price = Column(Float)
    pnl = Column(Float)
    raw = Column(Text)
    session = relationship("Session", back_populates="trades")


def init_db(path: str = "sqlite:///nevup_memory.db"):
    engine = create_engine(path, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine)
