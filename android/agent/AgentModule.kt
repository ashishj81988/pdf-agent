package com.pdfediter.pdfmanager.pdftool.pdfutils.agent

import dagger.Binds
import dagger.Module
import dagger.hilt.InstallIn
import dagger.hilt.components.SingletonComponent
import javax.inject.Singleton

@Module
@InstallIn(SingletonComponent::class)
abstract class AgentModule {
    @Binds
    @Singleton
    abstract fun bindAgentLlm(impl: RoutingAgentLlm): AgentLlm
}
